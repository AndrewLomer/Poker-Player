"""Train the latent-card whole-hand policy (poker_player.trajnet.TrajNet) on scripts/build_traj_data.py output.

    python scripts/train_traj.py --data data/processed/traj_v1 --out models/traj_v1 --max-traj 4000000

Loss per player-hand: shown (reached showdown): -log prior(c*) - sum_t log pi(a_t | c*, x_t);
hidden: -log sum_c prior(c) prod_t pi(a_t | c, x_t). prior = uniform over combos not clashing with the final board or
other players' showdown cards. Valid because on the training sites cards are shown iff the hand reaches showdown
(missing at random given the public sequence; see build_traj_data.py).
--mono W adds W * (summed preflop fold-monotonicity violations per trajectory, trajnet.mono_penalty) to the loss;
--river-mono W adds W * (summed river fold-monotonicity violations per trajectory, trajnet.river_mono_penalty);
--showdown uses the showdown outcomes (build_traj_data.py sd/beat/cond/fboard/site): a player who LOST at showdown
has a combo that loses to the best winner's shown hand, and whether a loser's cards are shown is modelled by
trajnet.ShowModel (hidden: sum_c prior pi 1[c loses] (1 - s(c)); shown: prior pi s(c*)). Needed for PS/FTP/IPN, where
losers' cards are often hidden and winners' never; harmless on ABS/ONG/PTY (every loser shown, s -> 1).
--init PATH starts from a trained model.pt (fine-tuning).

Evaluation (val/test, reports/traj/<out>.md):
  * predictive action log loss, P(a_t | public x_t, the player's earlier actions this hand) = sum_c post_t(c)
    pi(a_t | c, x_t) with post_t from the prior (board at t, no other players' cards) and the earlier actions,
    compared with the main model P(a_t | x_t) on the same decisions, by street;
  * hand reading on shown hands: log posterior of the true combo after all actions vs the uniform prior;
  * preflop policy by hand class in common spots (the identification check that policy_v4 failed: AA folding).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.cards import CLASS_NAMES, NAME_TO_CLASS  # noqa: E402
from poker_player.combos import N_COMBOS  # noqa: E402
from poker_player.nets import Prep  # noqa: E402
from poker_player.trajnet import (ShowModel, TrajNet, combo_bits, combo_classes, dominance_edges,  # noqa: E402
                                  mono_penalty, river_mono_penalty, showdown_logterm)


class Split:
    """A subset of trajectories of one split, preprocessed, in CPU memory."""

    def __init__(self, root: Path, split: str, meta: dict, prep: Prep | None, max_traj: int, seed: int,
                 keep_raw: bool = False, main=None, pick: np.ndarray | None = None, sizer=None):
        cols = meta["columns"]
        n, k = meta["rows"][split], len(cols)
        start = np.fromfile(root / f"{split}.start.i64", np.int64)
        T = len(start) - 1
        rng = np.random.default_rng(seed)
        if pick is None:
            pick = np.sort(rng.choice(T, min(max_traj, T), replace=False)) if max_traj and max_traj < T else np.arange(T)
        lens = (start[pick + 1] - start[pick])
        idx = np.repeat(start[pick], lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        X = np.memmap(root / f"{split}.X.f32", np.float32, "r", shape=(n, k))
        Xs = np.concatenate([np.asarray(X[idx[i:i + 2_000_000]]) for i in range(0, len(idx), 2_000_000)])
        self.prep = prep or Prep(Xs[rng.choice(len(Xs), min(len(Xs), 2_000_000), replace=False)], cols,
                                 meta["categories"])
        nums, cats = [], []
        for i in range(0, len(Xs), 1_000_000):
            a, b = self.prep(Xs[i:i + 1_000_000])
            nums.append(a.astype(np.float16)); cats.append(b.astype(np.int16))
        self.num, self.cat = np.concatenate(nums), np.concatenate(cats)
        self.off = None
        if main is not None:   # main model log probs, fixed offset
            k_main = len(main.feature_name())
            self.off = np.concatenate([np.log(np.clip(main.predict(Xs[i:i + 1_000_000, :k_main], num_threads=10),
                                                      1e-8, 1)).astype(np.float16)
                                       for i in range(0, len(Xs), 1_000_000)])
        self.facing = Xs[:, cols.index("facing_bet")] > 0
        self.pre = Xs[:, cols.index("street")] == 0
        # bet sizes: label per bet/raise row, the size model's log probs (fixed offset) and the valid buckets
        self.size = None
        if sizer is not None and (root / f"{split}.size.i8").exists():
            from poker_player.sizing import context, renormalize

            size = np.fromfile(root / f"{split}.size.i8", np.int8)[idx]
            r = np.flatnonzero(size >= 0)
            ns = len(np.fromfile(root / f"{split}.size.i8", np.int8))
            sstat = np.memmap(root / f"{split}.sstat.f32", np.float32, "r", shape=(ns, sizer.num_feature() - k))
            ctx = context(self.pre[r], self.facing[r])
            soff = []
            for i in range(0, len(r), 1_000_000):
                j = r[i:i + 1_000_000]
                Z = np.concatenate([Xs[j], np.asarray(sstat[idx[j]])], 1)
                P = renormalize(sizer.predict(Z, num_threads=10), ctx[i:i + 1_000_000])
                soff.append(np.log(np.clip(P, 1e-8, 1)).astype(np.float16))
            self.size = size
            self.spos = np.full(len(size), -1, np.int64)
            self.spos[r] = np.arange(len(r))
            self.soff = np.concatenate(soff) if soff else np.zeros((0, 15), np.float16)
            self.sctx = ctx.astype(np.int8)
        self.raw = Xs if keep_raw else None
        del Xs
        self.y = np.fromfile(root / f"{split}.y.i8", np.int8)[idx].astype(np.int64)
        self.board = np.fromfile(root / f"{split}.board.i8", np.int8).reshape(n, 5)[idx].astype(np.int64)
        self.combo = np.fromfile(root / f"{split}.combo.i16", np.int16)[pick].astype(np.int64)
        self.dead = np.fromfile(root / f"{split}.dead.i64", np.int64)[pick]
        self.sd = None                                       # showdown outcomes (older builds do not have them)
        if (root / f"{split}.sd.i8").exists():
            self.sd = np.fromfile(root / f"{split}.sd.i8", np.int8)[pick].astype(np.int64)
            self.beat = np.fromfile(root / f"{split}.beat.i16", np.int16)[pick].astype(np.int64)
            self.cond = np.fromfile(root / f"{split}.cond.i8", np.int8)[pick].astype(np.int64)
            self.site = np.fromfile(root / f"{split}.site.i8", np.int8)[pick].astype(np.int64)
            self.fboard = np.fromfile(root / f"{split}.fboard.i8", np.int8).reshape(-1, 5)[pick].astype(np.int64)
        self.len = lens
        self.start = np.r_[0, np.cumsum(lens)]
        self.T = len(pick)

    def batch(self, tids: np.ndarray, dev):
        lens = self.len[tids]
        idx = np.repeat(self.start[tids], lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        seg = np.repeat(np.arange(len(tids)), lens)
        t = lambda a, **kw: torch.as_tensor(a, **kw).to(dev, non_blocking=True)  # noqa: E731
        size = None
        if self.size is not None:
            from poker_player.sizing import valid_mask

            rr = np.flatnonzero(self.size[idx] >= 0)
            sp = self.spos[idx[rr]]
            size = (t(rr), t(self.size[idx[rr]].astype(np.int64)), t(self.soff[sp]).float(),
                    t(valid_mask(self.sctx[sp])))
        return dict(num=t(self.num[idx], dtype=torch.float16).float(), cat=t(self.cat[idx]).long(),
                    facing=t(self.facing[idx]), pre=t(self.pre[idx]), board=t(self.board[idx]), y=t(self.y[idx]),
                    seg=t(seg), last=t(np.cumsum(lens) - 1), first=t(np.cumsum(lens) - lens),
                    combo=t(self.combo[tids]), dead=t(self.dead[tids]), idx=idx,
                    off=None if self.off is None else t(self.off[idx]).float(), size=size,
                    **({} if self.sd is None else dict(sd=t(self.sd[tids]), beat=t(self.beat[tids]),
                                                       cond=t(self.cond[tids]), site=t(self.site[tids]),
                                                       fboard=t(self.fboard[tids]))))


def board_bits(board: torch.Tensor) -> torch.Tensor:
    """(N, 5) card ids (-1 none) -> (N,) int64 bitmask."""
    one = torch.ones_like(board)
    return torch.where(board >= 0, one << board.clamp(min=0), torch.zeros_like(board)).sum(1)


def traj_loss(model, b, bits, mono=0.0, edges=None, river_mono=0.0, show=None):
    """Mean negative log likelihood per trajectory (+ mono * preflop monotonicity violations per trajectory, also
    stored in model.last_mono), and the per-decision log pi (N, 1326, 3). With a ShowModel `show` and outcome fields
    in the batch, trajectories lost at showdown get the showdown term (trajnet.showdown_logterm)."""
    lp = model.decision_logp(b["num"], b["cat"], b["facing"], b["pre"], b["board"], b["off"], b.get("size"))
    la = lp.gather(2, b["y"][:, None, None].expand(-1, N_COMBOS, 1)).squeeze(2)       # (N, 1326)
    if getattr(model, "last_size_la", None) is not None:                              # + log P(size | combo)
        la = la.index_add(0, model.last_size_la[0], model.last_size_la[1].to(la.dtype))
    S = torch.zeros(len(b["combo"]), N_COMBOS, device=la.device).index_add_(0, b["seg"], la)
    blocked = board_bits(b["board"][b["last"]]) | b["dead"]
    valid = (bits[None] & blocked[:, None]) == 0
    logprior = torch.where(valid, -torch.log(valid.sum(1, keepdim=True).float()), torch.full_like(S, -math.inf))
    shown = b["combo"] >= 0
    full = S + logprior
    if show is not None and "sd" in b:
        L = torch.nonzero(b["sd"] == 2).squeeze(1)
        if len(L):
            term = showdown_logterm(b["fboard"][L], b["beat"][L], shown[L], b["site"][L], b["cond"][L], show)
            # drop the term where the record is inconsistent (a shown "loser" whose cards do not lose to the
            # winner's, e.g. odd split / side pots on PTY; or no combo the hidden loser could hold): log 0 -> NaN
            tot = full.index_select(0, L) + term
            fin = torch.where(shown[L], tot.gather(1, b["combo"][L].clamp(min=0)[:, None]).squeeze(1),
                              tot.max(1).values).isfinite()
            model.last_sd_dropped = int((~fin).sum())
            term = torch.where(fin[:, None], term, torch.zeros_like(term))
            full = full + torch.zeros_like(full).index_copy(0, L, term)
    ll = torch.where(shown, full.gather(1, b["combo"].clamp(min=0)[:, None]).squeeze(1), torch.logsumexp(full, 1))
    loss = -ll.mean()
    model.last_mono = 0.0
    if mono and model.last_pre_lp is not None:
        pen = mono_penalty(model.last_pre_lp.float(), edges).sum() / len(ll)
        model.last_mono = float(pen)
        loss = loss + mono * pen
    model.last_rmono = 0.0
    if river_mono and model.last_river is not None:
        pen = river_mono_penalty(*model.last_river).sum() / len(ll)
        model.last_rmono = float(pen)
        loss = loss + river_mono * pen
    return loss, lp, la, S, logprior


@torch.no_grad()
def evaluate(model, D: Split, dev, main_p: np.ndarray | None, bs=1024):
    """Per-decision predictive log loss + hand reading. Returns dict of arrays over D's decisions/trajectories."""
    model.eval()
    bits = combo_bits(dev)
    N = len(D.y)
    pred = np.zeros((N, 3), np.float32)
    true_lp, prior_lp, tr_nll = np.full(D.T, np.nan), np.full(D.T, np.nan), np.zeros(D.T)
    size_ll, size_base = np.full(N, np.nan), np.full(N, np.nan)     # per bet/raise row: -log P(size), model / offset
    for i in range(0, D.T, bs):
        tids = np.arange(i, min(i + bs, D.T))
        b = D.batch(tids, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_vec, lp, la, S, logprior = traj_loss(model, b, bits)
        # exclusive cumulative sum of log pi(a_s | c) over earlier decisions of the same trajectory
        cum = torch.cumsum(la, 0)
        cum_traj_start = (cum - la)[b["first"]]                                         # (T, 1326)
        prev = cum - la - cum_traj_start[b["seg"]]
        valid_t = (bits[None] & board_bits(b["board"])[:, None]) == 0                   # board at t only
        logpost = torch.where(valid_t, prev, torch.full_like(prev, -math.inf))
        post = torch.softmax(logpost, 1)
        p = torch.einsum("nk,nka->na", post, lp.exp())
        pred[b["idx"]] = p.float().cpu().numpy()
        if getattr(model, "last_size_la", None) is not None and b.get("size") is not None:
            # predictive size: posterior after earlier decisions AND this decision's action (the raise), then
            # P(size) = sum_c post(c) P(size | c); the size model alone = the offset at the label
            rows, sla = model.last_size_la
            act = lp.gather(2, b["y"][:, None, None].expand(-1, N_COMBOS, 1)).squeeze(2)[rows]
            lpst = torch.log_softmax(torch.where(valid_t[rows], prev[rows] + act.float(),
                                                 torch.full_like(act.float(), -math.inf)), 1)
            ps = torch.logsumexp(lpst + sla.float(), 1)
            r_np = b["idx"][rows.cpu().numpy()]
            size_ll[r_np] = -ps.cpu().numpy()
            _, lab, soff, _ = b["size"]
            size_base[r_np] = -soff.gather(1, lab[:, None]).squeeze(1).cpu().numpy()
        shown = (b["combo"] >= 0)
        post_all = torch.log_softmax(S + logprior, 1)
        tl = post_all.gather(1, b["combo"].clamp(min=0)[:, None]).squeeze(1)
        pl = logprior.gather(1, b["combo"].clamp(min=0)[:, None]).squeeze(1)
        sh = shown.cpu().numpy()
        true_lp[tids[sh]] = tl.cpu().numpy()[sh]
        prior_lp[tids[sh]] = pl.cpu().numpy()[sh]
    model.train()
    return {"pred": pred, "true_lp": true_lp, "prior_lp": prior_lp, "size_ll": size_ll, "size_base": size_base}


@torch.no_grad()
def preflop_table(model, D: Split, cols, dev, hands=("AA", "KK", "QQ", "AKs", "AKo", "JTs", "77", "54s", "K9o", "72o")):
    """Mean pi(a | class) over preflop first-decision rows in a few spot types (val)."""
    model.eval()
    X = D.raw
    first = np.zeros(len(D.y), bool)
    first[D.start[:-1]] = True
    pos = X[:, cols.index("position")]
    facing = X[:, cols.index("facing_bet")] > 0
    raises = X[:, cols.index("raises_this_street")]
    pre = D.pre & first
    from poker_player.features import POSITIONS
    spots = {"unopened CO": pre & (raises == 0) & (pos == POSITIONS.index("CO")) & facing,
             "unopened BTN": pre & (raises == 0) & (pos == POSITIONS.index("BTN")) & facing,
             "facing 1 raise (any)": pre & (raises == 1),
             "facing 2+ raises": pre & (raises >= 2)}
    cls = [NAME_TO_CLASS[h] for h in hands]
    rows = []
    for name, m in spots.items():
        idx = np.flatnonzero(m)[:20000]
        if not len(idx):
            continue
        acc = np.zeros((len(cls), 3))
        for i in range(0, len(idx), 4096):
            j = idx[i:i + 4096]
            num = torch.as_tensor(D.num[j], dtype=torch.float16).float().to(dev)
            cat = torch.as_tensor(D.cat[j]).long().to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a, base = model.encode_x(num, cat)
                off = None if D.off is None else torch.as_tensor(D.off[j]).float().to(dev)
                lp = model.logp(a, base, model.preflop_card_enc(dev), torch.as_tensor(facing[j]).to(dev), off)
            acc += lp.exp()[:, cls].sum(0).float().cpu().numpy()
        acc /= len(idx)
        for h, p in zip(hands, acc):
            rows.append({"spot": name, "rows": len(idx), "hand": h, "fold": p[0], "call": p[1], "raise": p[2]})
    model.train()
    return rows


def logloss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/traj_all2")
    ap.add_argument("--main", default="models/main")
    ap.add_argument("--out", default="models/traj_v1")
    ap.add_argument("--max-traj", type=int, default=4_000_000)
    ap.add_argument("--chunk-traj", type=int, default=0, help="load training trajectories in chunks of this many "
                    "(0 = all at once)")
    ap.add_argument("--val-traj", type=int, default=300_000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024, help="trajectories per step")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--main-offset", action="store_true", help="add the main model's log probs as a fixed offset")
    ap.add_argument("--mono", type=float, default=0.0, help="weight of the preflop fold-monotonicity penalty")
    ap.add_argument("--river-mono", type=float, default=0.0, help="weight of the river fold-monotonicity penalty")
    ap.add_argument("--showdown", action="store_true", help="use showdown outcomes + the loser show-rate model")
    ap.add_argument("--sizes", action="store_true", help="also model bet sizes given the cards (size head; offset "
                    "= --sizer's log probs; data needs size.i8/sstat.f32)")
    ap.add_argument("--sizer", default="models/sizing_v2")
    ap.add_argument("--show-lr", type=float, default=1e-2, help="learning rate of the show-rate model")
    ap.add_argument("--init", default=None, help="model.pt to start from")
    ap.add_argument("--sites", nargs="+", default=None, help="train only on these sites (e.g. ABS ONG PTY)")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop training after this long (0 = no limit)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    t0 = time.time()
    dev = "cuda"
    root, out = Path(args.data), Path(args.out)
    meta = json.loads((root / "meta.json").read_text())
    cols = meta["columns"]
    import lightgbm as lgb

    main_b = lgb.Booster(model_file=str(ROOT / args.main / "model.txt")) if args.main_offset else None
    # training trajectories, loaded in chunks (--chunk-traj) so that all of a big data set need not fit in RAM;
    # the next chunk is loaded in a background thread while the current one trains
    T_all = len(np.fromfile(root / "train.start.i64", np.int64)) - 1
    rng0 = np.random.default_rng(args.seed)
    pool = np.arange(T_all)
    if args.sites:                                  # train on these sites only (data must have site.i8)
        site = np.fromfile(root / "train.site.i8", np.int8)
        pool = pool[np.isin(site, [meta["sites_index"].index(x) for x in args.sites])]
    pick = (np.sort(rng0.choice(pool, args.max_traj, replace=False)) if args.max_traj and args.max_traj < len(pool)
            else pool)
    csize = args.chunk_traj or len(pick)
    chunks = [pick[i:i + csize] for i in range(0, len(pick), csize)]
    init_prep = None                                # a fine-tune keeps the starting model's feature scaling
    if args.init and (ROOT / args.init).parent.joinpath("meta.json").exists():
        init_prep = Prep.from_state(json.loads((ROOT / args.init).parent.joinpath("meta.json").read_text())["prep"])
    sizer = lgb.Booster(model_file=str(ROOT / args.sizer / "model.txt")) if args.sizes else None
    tr = Split(root, "train", meta, init_prep, 0, args.seed, main=main_b, pick=chunks[0], sizer=sizer)
    if args.sizes and tr.size is None:
        sys.exit("--sizes needs data built with size.i8 / sstat.f32 (scripts/build_traj_data.py)")
    prep = tr.prep
    va = Split(root, "val", meta, prep, args.val_traj, args.seed, keep_raw=True, main=main_b, sizer=sizer)
    n_train = len(pick)
    print(f"train {n_train:,} traj in {len(chunks)} chunk(s), first {tr.T:,} traj / {len(tr.y):,} dec | "
          f"val {va.T:,} / {len(va.y):,} | {time.time() - t0:.0f}s", flush=True)

    n_num = tr.num.shape[1]
    model = TrajNet(n_num, tr.prep.cat_sizes, args.hidden, args.layers, args.width, sizes=args.sizes).to(dev)
    if args.init:
        missing, unexpected = model.load_state_dict(torch.load(ROOT / args.init, map_location=dev), strict=False)
        assert not unexpected and all(k.startswith("size_") for k in missing), (missing, unexpected)
    edges = tuple(e.to(dev) for e in dominance_edges())
    show = ShowModel().to(dev) if args.showdown else None
    if args.showdown and tr.sd is None:
        sys.exit("--showdown needs data built with showdown outcomes (scripts/build_traj_data.py)")
    groups = [{"params": list(model.parameters()), "lr": args.lr, "weight_decay": 1e-5}]
    max_lr = [args.lr]
    if show is not None:
        # start each site x situation at the observed share of losers shown (first chunk); its own, higher lr
        lost = tr.sd == 2
        with torch.no_grad():
            for si in range(show.alpha.shape[0]):
                for ci in range(show.alpha.shape[1]):
                    m = lost & (tr.site == si) & (tr.cond == ci)
                    if m.sum() >= 20:
                        r = float(np.clip((tr.combo[m] >= 0).mean(), 0.002, 0.998))
                        show.alpha[si, ci] = math.log(r / (1 - r))
        groups.append({"params": list(show.parameters()), "lr": args.show_lr, "weight_decay": 0.0})
        max_lr.append(args.show_lr)
    params = [q for g in groups for q in g["params"]]
    opt = torch.optim.AdamW(groups)
    steps = args.epochs * sum(math.ceil(len(c) / args.batch) for c in chunks)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr, total_steps=steps, pct_start=0.05)
    bits = combo_bits(dev)
    rng = np.random.default_rng(args.seed)

    def val_nll(n=50_000):
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for i in range(0, min(n, va.T), 2048):
                tids = np.arange(i, min(i + 2048, va.T, n))
                b = va.batch(tids, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, *_ = traj_loss(model, b, bits, show=show)
                tot += float(loss) * len(tids); cnt += len(tids)
        model.train()
        return tot / cnt

    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(1)
    load = lambda ci: Split(root, "train", meta, prep, 0, args.seed, main=main_b, pick=chunks[ci],  # noqa: E731
                            sizer=sizer)
    order = [ci for ep in range(args.epochs)
             for ci in (([0] + list(rng.permutation(np.arange(1, len(chunks))))) if ep == 0 else rng.permutation(len(chunks)))]
    loaded = {0: tr}
    step, hist, stop, run, run_m, run_r, n_dec = 0, [], False, 0.0, 0.0, 0.0, 0
    for oi, ci in enumerate(order):
        ep = oi // len(chunks)
        tr = loaded.pop(ci) if ci in loaded else fut.result()
        fut = pool.submit(load, order[oi + 1]) if oi + 1 < len(order) and len(chunks) > 1 else None
        if len(chunks) == 1 and oi + 1 < len(order):
            loaded[order[oi + 1]] = tr
        n_dec = max(n_dec, len(tr.y))
        print(f"ep {ep} chunk {ci} ({tr.T:,} traj) | {time.time() - t0:.0f}s", flush=True)
        perm = rng.permutation(tr.T)
        for i in range(0, tr.T, args.batch):
            b = tr.batch(perm[i:i + args.batch], dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, *_ = traj_loss(model, b, bits, args.mono, edges, args.river_mono, show)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); step += 1
            run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
            run_m = 0.98 * run_m + 0.02 * model.last_mono if step > 1 else model.last_mono
            run_r = 0.98 * run_r + 0.02 * model.last_rmono if step > 1 else model.last_rmono
            if step % 500 == 0:
                v = val_nll()
                hist.append({"step": step, "train": run, "mono": run_m, "river_mono": run_r, "val": v, "min": (time.time() - t0) / 60})
                print(f"ep {ep} step {step}/{steps} train {run:.4f} mono {run_m:.4f} rmono {run_r:.4f} val {v:.4f} | {time.time() - t0:.0f}s "
                      f"| gpu {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
                stop = True
                break
        del tr
        if stop:
            break
    pool.shutdown(wait=False, cancel_futures=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    if show is not None:
        torch.save(show.state_dict(), out / "show.pt")
    (out / "meta.json").write_text(json.dumps({"columns": cols, "categories": meta["categories"], "n_num": n_num,
                                               "prep": prep.state(), "args": vars(args), "history": hist,
                                               "data_meta": {k: meta[k] for k in ("sites", "files", "rows",
                                                                                  "trajectories")}}, indent=2))
    print(f"saved | {time.time() - t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ evaluation on val
    import pandas as pd

    ev = evaluate(model, va, dev, None)
    booster = lgb.Booster(model_file=str(ROOT / args.main / "model.txt"))
    mp = booster.predict(va.raw[:, :len(booster.feature_name())])
    y = va.y
    street = va.raw[:, cols.index("street")].astype(int)
    first = np.zeros(len(y), bool); first[va.start[:-1]] = True
    rows = []
    for name, m in [("all", np.ones(len(y), bool)), ("preflop", street == 0), ("preflop, first decision", (street == 0) & first),
                    ("preflop, later", (street == 0) & ~first), ("flop", street == 1), ("turn", street == 2),
                    ("river", street == 3)]:
        a, b_ = logloss(ev["pred"][m], y[m]), logloss(mp[m], y[m])
        rows.append({"decisions": name, "rows": int(m.sum()), "traj model": a, "main model": b_,
                     "change %": 100 * (a / b_ - 1)})
    L = pd.DataFrame(rows)
    sh = ~np.isnan(ev["true_lp"])
    read = {"shown trajectories": int(sh.sum()), "mean log prior(true combo)": float(ev["prior_lp"][sh].mean()),
            "mean log posterior(true combo)": float(ev["true_lp"][sh].mean()),
            "info gained (nats)": float((ev["true_lp"] - ev["prior_lp"])[sh].mean())}
    pt = pd.DataFrame(preflop_table(model, va, cols, dev))
    srows = []
    if not np.isnan(ev["size_ll"]).all():
        sm = ~np.isnan(ev["size_ll"])
        for name, m in [("all", sm)] + [(nm, sm & (street == k)) for k, nm in enumerate(["preflop", "flop", "turn",
                                                                                          "river"])]:
            a_, b_ = float(ev["size_ll"][m].mean()), float(ev["size_base"][m].mean())
            srows.append({"bets/raises": name, "rows": int(m.sum()), "traj model": a_, "size model": b_,
                          "change %": 100 * (a_ / b_ - 1)})
    (out / "eval.json").write_text(json.dumps({"logloss": rows, "hand_reading": read, "size": srows,
                                               "preflop": pt.to_dict("records")}, indent=2))

    def block(df):
        return "```\n" + df.round(4).to_string(index=False) + "\n```"
    R = [f"# Latent-card whole-hand policy `{out}`", "",
         f"Data {args.data} (sites {meta['sites']}); train {n_train:,} trajectories, "
         f"val {va.T:,} ({len(va.y):,}). {step} steps, {(time.time() - t0) / 60:.0f} min.", "",
         "## Predictive action log loss on val (P(a_t | x_t, earlier actions of the player this hand))", "", block(L), "",
         *(["## Predictive size log loss on val (P(size | x_t, earlier actions and this raise; cards marginalised) "
            f"vs {args.sizer})", "", block(pd.DataFrame(srows)), ""] if srows else []),
         "## Hand reading on shown val hands (posterior after all the player's actions)", "",
         "```\n" + json.dumps(read, indent=2) + "\n```", "",
         "## Preflop policy by hand class, first decision (val rows)", "",
         block(pt.pivot_table(index=["spot", "hand"], values=["fold", "call", "raise"], sort=False)
               .reset_index()[["spot", "hand", "fold", "call", "raise"]]), "",
         "## Training", "", block(pd.DataFrame(hist).tail(10)), ""]
    if show is not None:
        from poker_player.trajnet import N_COND, N_SITES

        sites = meta.get("sites_index", [str(i) for i in range(N_SITES)])
        conds = meta.get("cond", [str(c) for c in range(N_COND)])
        rows_s = []
        with torch.no_grad():
            for si in range(N_SITES):
                for ci in range(N_COND):
                    st, ct = torch.tensor([si], device=dev), torch.tensor([ci], device=dev)
                    gaps = torch.tensor([[0.0, 1.0, 3.0]], device=dev)
                    same = torch.tensor([[True, False, False]], device=dev)
                    s_ = torch.sigmoid(show(st, ct, gaps, same))[0].tolist()
                    rows_s.append({"site": sites[si], "situation": conds[ci], "same category": s_[0],
                                   "1 category below": s_[1], "3 below": s_[2]})
        R += ["## Learned loser show rates (trajnet.ShowModel)", "", block(pd.DataFrame(rows_s)), ""]
    (ROOT / "reports" / "traj").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "traj" / f"{out.name}.md").write_text("\n".join(R))
    print("\n".join(R))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
