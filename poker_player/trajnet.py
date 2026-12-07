"""Latent-card policy over whole hands: pi(fold, check/call, bet/raise | hole-card combo, public state), all streets.

Trained by scripts/train_traj.py on whole-hand trajectories (scripts/build_traj_data.py). The hole cards are one latent
variable per player-hand: a hidden trajectory's likelihood is sum_c prior(c) prod_t pi(a_t | c, x_t).

Network: x -> MLP -> h; card input (combo features on the board, or the hand class preflop) -> MLP -> g;
logits(c, x) = out(gelu(A h + g(c))) + base(h) [+ main model log probs as a fixed offset, --main-offset]. The interaction is one layer so that all 1,326 combos can be scored
for every postflop decision; preflop only the 169 hand classes are scored and broadcast to combos.

Preflop monotonicity (--mono in train_traj.py): the data barely identify how often strong hands fold preflop (hand
reading only sees showdown hands, which never folded), and unconstrained training on all data let AA fold 2-10%
unopened and more than QQ (traj_v4). `mono_penalty` penalises log P(fold) of a hand exceeding that of a hand it
dominates, over a partial order of the 169 classes (`dominance_edges`).
River monotonicity (--river-mono): on the river there are no draws, so the made-hand category (high card < pair < two
pair < trips < straight < flush < full house < quads < straight flush) is an exact showdown order. traj_v5_mono let
strong river hands fold more than the best pair (two pair 12-18% vs top pair 7%; on PS the nut straight 13%).
`river_mono_penalty` penalises log P(fold) of a combo exceeding the lowest log P(fold) of any combo in a LOWER
category, on river decisions facing a bet. Flop/turn are left alone: draws (high card) can rightly fold less than
weak pairs.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from poker_player.cards import N_CLASSES
from poker_player.combos import COMBO_CARDS, N_COMBOS, combo_class, combo_features

CARD_IN = 31          # card_numeric() width
CLASS_NUM = 5         # pair, suited, high, low, preflop equity

_CC = None


def combo_classes(dev) -> torch.Tensor:
    global _CC
    if _CC is None:
        _CC = torch.as_tensor(combo_class())
    return _CC.to(dev)


def combo_bits(dev) -> torch.Tensor:
    """1326 int64 bitmasks of each combo's two cards."""
    C = torch.as_tensor(COMBO_CARDS)
    return ((torch.ones_like(C[:, 0]) << C[:, 0]) | (torch.ones_like(C[:, 1]) << C[:, 1])).to(dev)


def class_numeric() -> torch.Tensor:
    from poker_player.sizing import card_features

    cf = torch.as_tensor(card_features(np.arange(N_CLASSES)), dtype=torch.float32)   # class, pair, suited, hi, lo, eq
    return torch.stack([cf[:, 1], cf[:, 2], cf[:, 3] / 12, cf[:, 4] / 12, cf[:, 5]], 1)


def card_numeric(H: torch.Tensor | None, shape=None, dev=None) -> torch.Tensor:
    """HS_COLS tensor (..., 14) -> (..., CARD_IN) network input; H None = preflop (all zero but the preflop flag)."""
    if H is None:
        out = torch.zeros(*shape, CARD_IN, device=dev)
        out[..., -1] = 1.0
        return out
    cat, bcat, imp, pk, kick = H[..., 0], H[..., 1], H[..., 2], H[..., 3], H[..., 4]
    parts = [F.one_hot(cat.long(), 9).float(), (bcat / 8)[..., None], imp[..., None],
             F.one_hot(pk.long(), 6).float(), (torch.nan_to_num(kick, 0.0) / 14)[..., None],
             torch.isnan(kick).float()[..., None], H[..., 5:11],
             F.one_hot(H[..., 11].long().clamp(0, 2), 3).float(), (H[..., 12] / 2)[..., None], H[..., 13:14],
             torch.zeros_like(cat)[..., None]]
    return torch.cat(parts, -1)


def dominance_edges() -> tuple[torch.Tensor, torch.Tensor]:
    """(strong, weak) class index pairs: the strong hand should fold no more often than the weak one in any spot.
    Pairs: RR >= (R-1)(R-1) and RR >= R(R-1)s. Same ranks: suited >= offsuit. Non-pairs of the same suitedness:
    (h, l) >= (h-1, l-1) (same gap, both cards higher) and (h, l) >= (h, l-1) (better kicker), except A6 >= A5
    (wheel aces are often played more)."""
    from poker_player.cards import NAME_TO_CLASS, RANKS

    R = RANKS
    pair = lambda r: R[r] * 2                          # noqa: E731
    nonp = lambda h, l, s: R[h] + R[l] + s             # noqa: E731
    E = []
    for r in range(1, 13):
        E += [(pair(r), pair(r - 1)), (pair(r), nonp(r, r - 1, "s"))]
    for h in range(1, 13):
        for l in range(h):
            E.append((nonp(h, l, "s"), nonp(h, l, "o")))
            for sfx in "so":
                if l >= 1:
                    E.append((nonp(h, l, sfx), nonp(h - 1, l - 1, sfx)))
                    if not (h == 12 and l == 4):
                        E.append((nonp(h, l, sfx), nonp(h, l - 1, sfx)))
    st = torch.tensor([NAME_TO_CLASS[a] for a, _ in E])
    wk = torch.tensor([NAME_TO_CLASS[b] for _, b in E])
    return st, wk


def mono_penalty(lp_pre: torch.Tensor, edges) -> torch.Tensor:
    """lp_pre (n, 169, 3) log pi per hand class -> (n,) summed violations max(0, log P(fold|strong) - log P(fold|weak))."""
    st, wk = edges
    f = lp_pre[..., 0]
    return F.relu(f[:, st] - f[:, wk]).sum(1)


def river_mono_penalty(lp: torch.Tensor, cat: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    """lp (n, 1326, 3) log pi, cat (n, 1326) made-hand category 0-8, ok (n, 1326) combo possible -> (n,) summed
    violations max(0, log P(fold | c) - min over combos c' in a lower category of log P(fold | c'))."""
    big = 1e4
    f = lp[..., 0].float()
    fm = torch.where(ok, f, torch.full_like(f, big))
    m = torch.full((len(f), 9), big, device=f.device, dtype=f.dtype).scatter_reduce(1, cat, fm, "amin")
    lower = torch.cat([torch.full_like(m[:, :1], big), torch.cummin(m, 1).values[:, :-1]], 1)   # min over cats < k
    thr = lower.gather(1, cat)
    viol = torch.where(ok & (thr < big / 2), F.relu(f - thr), torch.zeros_like(f))
    return viol.sum(1)


class TrajNet(nn.Module):
    """Latent-card policy. With sizes=True it also gives P(bet-size bucket | combo, x) on bet/raise rows
    (poker_player.sizing, 15 buckets): logits = size_out(gelu(A h + g)) + size_base(h) + the size model's log
    probabilities (models/sizing_v2, a fixed offset), impossible buckets masked. Both size layers start at zero, so
    an untrained head reproduces the size model exactly and training learns only how cards tilt it."""

    def __init__(self, n_num: int, cat_sizes: list[int], hidden: int = 512, layers: int = 3, width: int = 128,
                 card_hidden: int = 128, emb: int = 8, class_emb: int = 16, sizes: bool = False):
        super().__init__()
        self.sizes = sizes
        self.embs = nn.ModuleList(nn.Embedding(s, emb) for s in cat_sizes)
        blocks, d = [], n_num + emb * len(cat_sizes)
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1)]
            d = hidden
        self.body = nn.Sequential(*blocks)
        self.A = nn.Linear(hidden, width)
        self.base = nn.Linear(hidden, 3)
        self.cls_emb = nn.Embedding(N_CLASSES, class_emb)
        self.card = nn.Sequential(nn.Linear(CARD_IN + class_emb + CLASS_NUM, card_hidden), nn.GELU(),
                                  nn.Linear(card_hidden, card_hidden), nn.GELU(), nn.Linear(card_hidden, width))
        self.out = nn.Linear(width, 3)
        self.register_buffer("cls_num", class_numeric())
        if sizes:
            from poker_player.sizing import N_SIZES

            self.size_base = nn.Linear(hidden, N_SIZES)
            self.size_out = nn.Linear(width, N_SIZES)
            for m in (self.size_base, self.size_out):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        self.last_size_la = None

    def encode_x(self, num, cat, with_size: bool = False):
        h = self.body(torch.cat([num] + [e(cat[:, i]) for i, e in enumerate(self.embs)], 1))
        if with_size:
            return self.A(h), self.base(h), (self.size_base(h) if self.sizes else None)
        return self.A(h), self.base(h)

    def size_logp(self, a, sbase, g, soff, valid):
        """a (N, W), sbase (N, 15), g (N, K, W) or (K, W), soff (N, 15) the size model's log probs, valid (N, 15)
        bool -> (N, K, 15) log P(size | card, x)."""
        z = F.gelu(a[:, None, :] + (g if g.dim() == 3 else g[None]))
        logits = (self.size_out(z) + sbase[:, None, :]).float() + soff[:, None, :].float()
        logits = logits.masked_fill(~valid[:, None, :], -1e4)
        return F.log_softmax(logits, -1)

    def encode_cards(self, card_num: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        return self.card(torch.cat([card_num, self.cls_emb(cls), self.cls_num[cls]], -1))

    def logp(self, a, base, g, facing, off=None):
        """a (N, W), base (N, 3), g (N, K, W) or (K, W), facing (N,) bool, off (N, 3) optional fixed offset (the
        main model's log probabilities) -> (N, K, 3) log pi."""
        z = F.gelu(a[:, None, :] + (g if g.dim() == 3 else g[None]))
        logits = (self.out(z) + base[:, None, :]).float()
        if off is not None:
            logits = logits + off[:, None, :].float()
        # no hard fold mask when not facing a bet: such folds happen in the data (0.06-0.2%); a mask cost ~27 nats
        # each (traj_v1/v2). The API zeroes them at prediction time.
        return F.log_softmax(logits, -1)

    def preflop_card_enc(self, dev):
        cls = torch.arange(N_CLASSES, device=dev)
        return self.encode_cards(card_numeric(None, (N_CLASSES,), dev), cls)          # (169, W)

    def postflop_card_enc(self, boards: torch.Tensor, with_feats: bool = False):
        """boards (U, 5) card ids -> (U, 1326, W) combo encodings (and the (U, 1326, 14) features and ok mask)."""
        H, ok = combo_features(boards)
        cls = combo_classes(boards.device)
        g = self.encode_cards(card_numeric(H), cls[None].expand(len(boards), -1))
        return (g, H, ok) if with_feats else g

    def decision_logp(self, num, cat, facing, pre, boards, off=None, size=None):
        """log pi for every combo: (N, 1326, 3). pre (N,) bool; boards (N, 5) (ignored preflop). The preflop rows'
        per-class (n_pre, 169, 3) log pi are kept in self.last_pre_lp (for mono_penalty), and for river rows facing a
        bet (log pi, made-hand category, ok mask) in self.last_river (for river_mono_penalty).
        size = (rows (R,) long, label (R,) long, soff (R, 15), valid (R, 15) bool) for bet/raise rows with a size:
        self.last_size_la = (rows, (R, 1326) log P(observed size | combo))."""
        self.last_pre_lp = self.last_river = self.last_size_la = None
        dev = num.device
        a, base, sbase = self.encode_x(num, cat, with_size=True)
        out = torch.empty(len(num), N_COMBOS, 3, device=dev)
        cc = combo_classes(dev)
        ip = torch.nonzero(pre).squeeze(1)
        if len(ip):
            lp = self.logp(a[ip], base[ip], self.preflop_card_enc(dev), facing[ip],
                           None if off is None else off[ip])                              # (n, 169, 3)
            out[ip] = lp[:, cc]
            self.last_pre_lp = lp
        iq = torch.nonzero(~pre).squeeze(1)
        if len(iq):
            ub, inv = torch.unique(boards[iq], dim=0, return_inverse=True)
            g, H, ok = self.postflop_card_enc(ub, with_feats=True)
            lq = self.logp(a[iq], base[iq], g[inv], facing[iq], None if off is None else off[iq])
            out[iq] = lq
            ir = torch.nonzero((ub[inv, 4] >= 0) & facing[iq]).squeeze(1)
            if len(ir):
                self.last_river = (lq[ir], H[inv[ir], :, 0].long(), ok[inv[ir]])
        if size is not None and self.sizes and len(size[0]):
            rows, lab, soff, valid = size
            sla = torch.empty(len(rows), N_COMBOS, device=dev)
            rp = pre[rows]
            jp, jq = torch.nonzero(rp).squeeze(1), torch.nonzero(~rp).squeeze(1)
            if len(jp):
                r = rows[jp]
                sl = self.size_logp(a[r], sbase[r], self.preflop_card_enc(dev), soff[jp], valid[jp])   # (n, 169, 15)
                sla[jp] = sl.gather(2, lab[jp][:, None, None].expand(-1, sl.shape[1], 1)).squeeze(2)[:, cc]
            if len(jq):
                r = rows[jq]
                ub2, inv2 = torch.unique(boards[r], dim=0, return_inverse=True)
                g2 = self.postflop_card_enc(ub2)
                sl = self.size_logp(a[r], sbase[r], g2[inv2], soff[jq], valid[jq])                    # (n, 1326, 15)
                sla[jq] = sl.gather(2, lab[jq][:, None, None].expand(-1, N_COMBOS, 1)).squeeze(2)
            self.last_size_la = (rows, sla)
        return out


N_SITES, N_COND = 6, 3          # build_traj_data.SITES; cond 0 all-in before river, 1 river last aggressor, 2 river called


class ShowModel(nn.Module):
    """P(a showdown LOSER's cards are shown | site, situation, how their hand compares with the winner's).

    logit = alpha[site, cond] + beta[site, cond] * (winner category - loser category) / 8
            + gamma[site, cond] * 1[same category]
    On ABS/ONG/PTY every loser is shown, so alpha there just grows; on PS/FTP it carries the card-dependent mucking
    found in the data (beaten river callers muck, close losers show)."""

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(N_SITES, N_COND))
        self.beta = nn.Parameter(torch.zeros(N_SITES, N_COND))
        self.gamma = nn.Parameter(torch.zeros(N_SITES, N_COND))

    def forward(self, site, cond, gap, same):
        """site, cond (n,) long; gap (n, K) float category gap >= 0; same (n, K) bool -> (n, K) logits."""
        a, b, g = (p[site, cond][:, None] for p in (self.alpha, self.beta, self.gamma))
        return a + b * gap / 8 + g * same.float()


def showdown_logterm(fboard, beat, shown, site, cond, show: ShowModel):
    """Extra log-likelihood per combo for trajectories that LOST at showdown (n of them).

    fboard (n, 5) final boards, beat (n,) best winner's combo, shown (n,) bool loser's cards shown.
    Returns (n, 1326): -inf where the combo cannot be the loser's (collides with the board or does not lose to the
    winner's hand), else log s(c) if shown, log(1 - s(c)) if hidden. Added to sum_t log pi + log prior before the
    shown-combo gather / hidden logsumexp."""
    from poker_player.combos import hand_ranks

    R, ok = hand_ranks(fboard)
    thr = R.gather(1, beat[:, None])
    lose = ok & (R < thr)
    cat_c, cat_w = R // 13 ** 5, thr // 13 ** 5
    logit = show(site, cond, (cat_w - cat_c).float(), cat_w == cat_c)
    term = torch.where(shown[:, None], F.logsigmoid(logit), F.logsigmoid(-logit))
    return torch.where(lose, term, torch.full_like(term, -math.inf))
