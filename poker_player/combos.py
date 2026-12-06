"""All 1,326 hole-card combos and vectorized (torch) hand-strength features for every combo on many boards.

Card id = rank * 4 + suit, rank 0 (deuce) .. 12 (ace), suit index into "cdhs". Combo k = (COMBO_CARDS[k, 0],
COMBO_CARDS[k, 1]), first card id < second. `combo_features(boards)` gives, for a (B, 5) tensor of board card ids
(-1 = not dealt yet, at least 3 dealt), a (B, 1326, len(HS_COLS)) tensor equal to poker_player.handstrength
.hand_features for every combo (kicker NaN where hand_features gives NaN), plus a (B, 1326) mask of combos that do
not collide with the board. Checked against the pure-Python version in tests/test_combos.py.
"""

from __future__ import annotations

import numpy as np
import torch

from poker_player.handstrength import HS_COLS

SUITS = "cdhs"
RANKS = "23456789TJQKA"
COMBO_CARDS = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], dtype=np.int64)   # 1326 x 2
N_COMBOS = len(COMBO_CARDS)


def card_id(s: str) -> int:
    return RANKS.index(s[0]) * 4 + SUITS.index(s[1])


def card_ids(s: str | None) -> list[int]:
    """'AhKd2c' -> [ids]; None / '' -> []."""
    return [card_id(s[i:i + 2]) for i in range(0, len(s), 2)] if s else []


def combo_index(hole: str) -> int:
    a, b = sorted(card_ids(hole))
    return int(a * 51 - a * (a - 1) // 2 + (b - a - 1))


def combo_class() -> np.ndarray:
    """1326: hand class (poker_player.cards, 0-168) of each combo."""
    from poker_player.cards import hand_class

    return np.array([hand_class(RANKS[a // 4] + SUITS[a % 4] + RANKS[b // 4] + SUITS[b % 4])
                     for a, b in COMBO_CARDS], dtype=np.int64)


def _straight(present: torch.Tensor) -> torch.Tensor:
    """present (..., 13) bool -> (...,) bool: five consecutive ranks (ace also low)."""
    ext = torch.cat([present[..., 12:13], present], -1).to(torch.int8)           # 14: ace-low first
    win = ext.unfold(-1, 5, 1).sum(-1)                                            # (..., 10)
    return (win == 5).any(-1)


def _category(rc: torch.Tensor, sp: torch.Tensor) -> torch.Tensor:
    """rc (..., 13) rank counts, sp (..., 4, 13) bool suit x rank presence -> best category 0-8 (int64)."""
    flush = sp.sum(-1) >= 5                                                       # (..., 4)
    sf = (_straight(sp) & flush).any(-1)
    n3 = (rc >= 3).sum(-1)
    n2 = (rc == 2).sum(-1)
    quads = (rc == 4).any(-1)
    fh = (n3 >= 2) | ((n3 >= 1) & (n2 >= 1))
    st = _straight(rc > 0)
    cat = torch.zeros(rc.shape[:-1], dtype=torch.int64, device=rc.device)
    for cond, v in [(n2 == 1, 1), (n2 >= 2, 2), (n3 >= 1, 3), (st, 4), (flush.any(-1), 5), (fh, 6), (quads, 7),
                    (sf, 8)]:
        cat = torch.where(cond, torch.full_like(cat, v), cat)
    return cat


def combo_features(boards: torch.Tensor, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """boards (B, 5) int64 card ids, -1 = not dealt. Returns (B, 1326, 14) float32 HS_COLS and (B, 1326) bool ok."""
    dev = device or boards.device
    boards = boards.to(dev)
    B = boards.shape[0]
    C = torch.as_tensor(COMBO_CARDS, device=dev)
    hole = torch.zeros(N_COMBOS, 52, dtype=torch.int8, device=dev)
    hole[torch.arange(N_COMBOS, device=dev)[:, None], C] = 1
    bd = torch.zeros(B, 53, dtype=torch.int8, device=dev)
    bd.scatter_(1, torch.where(boards >= 0, boards, 52), 1)
    bd = bd[:, :52]
    nb = (boards >= 0).sum(1)                                                     # (B,)
    ok = (hole[None].to(torch.int16) * bd[:, None].to(torch.int16)).sum(-1) == 0  # (B, 1326)

    allc = (hole[None] + bd[:, None]).clamp(max=1).view(B, N_COMBOS, 13, 4)       # (B, 1326, 13, 4)
    rc = allc.sum(-1).to(torch.int16)
    sp = allc.transpose(-1, -2).bool()                                            # (B, 1326, 4, 13)
    cat = _category(rc, sp)
    bmat = bd.view(B, 13, 4)
    brc = bmat.sum(-1).to(torch.int16)                                            # (B, 13)
    bsp = bmat.transpose(-1, -2).bool()                                           # (B, 4, 13)
    bcat = _category(brc, bsp)                                                    # (B,)

    hr = C // 4                                                                   # (1326, 2) rank 0-12
    hs = C % 4
    h1 = hr.max(1).values
    h2 = hr.min(1).values
    pocket = (h1 == h2)                                                           # (1326,)
    ranks = torch.arange(13, device=dev)
    top = torch.where(brc > 0, ranks, -1).max(1).values                          # (B,) top board rank
    bpresent = brc > 0                                                            # (B, 13)
    in1 = bpresent.gather(1, h1[None].expand(B, -1))                              # (B, 1326) h1 on board
    in2 = bpresent.gather(1, h2[None].expand(B, -1))
    # position of a rank among distinct board ranks, descending: number of distinct board ranks above it
    above = torch.flip(torch.cumsum(torch.flip(bpresent.to(torch.int16), [1]), 1), [1]) - bpresent.to(torch.int16)
    m = torch.where(in1, h1[None], torch.where(in2, h2[None], torch.zeros_like(h1)[None]))  # max matched rank
    matched = in1 | in2
    pos = above.gather(1, m)
    pk_match = torch.where(pos == 0, 2, torch.where(pos == 1, 3, 4))
    over_pair = pocket[None] & ~in1 & (h1[None] > top[:, None])
    under_pair = pocket[None] & ~in1 & ~(h1[None] > top[:, None])
    pair_kind = torch.where(over_pair, 1, torch.where(under_pair, 5, torch.where(matched, pk_match, 0)))
    other = torch.where(in1 & ~pocket[None], h2[None], h1[None])                  # the unmatched hole card
    nan = torch.full((B, N_COMBOS), float("nan"), device=dev)
    kicker = torch.where(pair_kind == 1, (h1[None] + 2).float().expand(B, -1), nan)
    kicker = torch.where((pair_kind == 2) & ~pocket[None], (other + 2).float(), kicker)
    is_set = pocket[None] & in1
    bcnt1 = brc.gather(1, h1[None].expand(B, -1))
    bcnt2 = brc.gather(1, h2[None].expand(B, -1))
    trips = ~pocket[None] & ((bcnt1 >= 2) | (bcnt2 >= 2))
    two_both = ~pocket[None] & in1 & in2

    # draws
    nsuit = allc.sum(-2)                                                          # (B, 1326, 4)
    hole_suit = torch.zeros(N_COMBOS, 4, dtype=torch.bool, device=dev)
    hole_suit[torch.arange(N_COMBOS, device=dev)[:, None], hs] = True
    best_missing = torch.where(~bsp, ranks, -1).max(-1).values                    # (B, 4)
    best_card = best_missing * 4 + torch.arange(4, device=dev)                    # (B, 4) card id
    holds_best = hole.bool()[:, best_card].permute(1, 0, 2)                       # (B, 1326, 4)
    made_flush = (cat == 5) | (cat == 8)
    hsu = hole_suit[None]
    nuts_flush = (made_flush[..., None] & hsu & (nsuit >= 5) & holds_best).any(-1)
    fd_s = (nb < 5)[:, None, None] & hsu & (nsuit == 4) & ~made_flush[..., None]
    fd = fd_s.any(-1)
    nfd = (fd_s & holds_best).any(-1)
    bdfd = ((nb == 3)[:, None, None] & hsu & (nsuit == 3)).any(-1)

    # straight outs: ranks not held that make a straight with the hole cards but not with the board alone
    present = rc > 0                                                              # (B, 1326, 13)
    outs = torch.zeros(B, N_COMBOS, dtype=torch.int16, device=dev)
    for add in range(13):
        a_all = present.clone()
        a_all[..., add] = True
        b_all = bpresent.clone()
        b_all[:, add] = True
        outs += (~present[..., add] & _straight(a_all) & ~_straight(b_all)[:, None]).to(torch.int16)
    outs = torch.where((nb < 5)[:, None] & (cat < 4), outs.clamp(max=2), torch.zeros_like(outs))
    no_own_pair = (cat == 0) | ((cat == 1) & (pair_kind == 0))
    over = torch.where(no_own_pair, (h1[None] > top[:, None]).to(torch.int16) + (h2[None] > top[:, None]).to(torch.int16),
                       torch.zeros_like(outs))

    cols = [cat, bcat[:, None].expand(-1, N_COMBOS), cat > bcat[:, None], pair_kind, kicker, is_set, trips, two_both,
            fd, nfd, bdfd, outs, over, nuts_flush]
    feats = torch.stack([c.float() if c.dtype != torch.float32 else c for c in cols], -1)
    assert feats.shape[-1] == len(HS_COLS)
    return feats, ok


def boards_tensor(boards: list[str | None]) -> torch.Tensor:
    out = np.full((len(boards), 5), -1, np.int64)
    for i, b in enumerate(boards):
        ids = card_ids(b)
        out[i, :len(ids)] = ids
    return torch.from_numpy(out)
