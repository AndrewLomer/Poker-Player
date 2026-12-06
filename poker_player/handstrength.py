"""Postflop hand-strength features from the hero's hole cards and the board (hero's view, no opponent cards).

    hand_features("AhKd", "Ac7d2s") -> dict of HS_COLS

Columns (all float, NaN when the cards are unknown):
    hs_cat            best 5-card hand: 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight, 5 flush,
                      6 full house, 7 quads, 8 straight flush
    hs_board_cat      the same for the board alone (a paired board gives everyone a pair)
    hs_improves       1 if the hole cards make a better category than the board alone
    hs_pair_kind      0 no pair of hero's own, 1 overpair, 2 top pair, 3 second pair, 4 lower pair,
                      5 pocket pair below the top card (an "underpair" here: between or below board cards)
    hs_kicker         top pair: the other hole card's rank (2-14); overpair: the pair rank; else NaN
    hs_set            pocket pair matching a board card
    hs_trips          one hole card matching a board pair
    hs_two_pair_both  two pair using both hole cards (each hole card pairs a board card)
    hs_flush_draw     4 to a flush using >= 1 hole card, no flush made (flop/turn; 0 on the river)
    hs_nut_flush_draw that flush draw, holding the best card of the suit not on the board
    hs_backdoor_fd    flop only: 3 to a flush using >= 1 hole card
    hs_straight_outs  ranks that would give a straight using a hole card (2 = open-ended, 1 = gutshot;
                      flop/turn, 0 if a straight is made or on the river)
    hs_overcards      hole cards above the board's top card (0-2)
    hs_nuts_flush     made flush with the best card of the suit not on the board (or the ace)
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np

RANKS = {r: i for i, r in enumerate("23456789TJQKA", start=2)}
HS_COLS = ["hs_cat", "hs_board_cat", "hs_improves", "hs_pair_kind", "hs_kicker", "hs_set", "hs_trips",
           "hs_two_pair_both", "hs_flush_draw", "hs_nut_flush_draw", "hs_backdoor_fd", "hs_straight_outs",
           "hs_overcards", "hs_nuts_flush"]


def _parse(s: str) -> list[tuple[int, str]]:
    return [(RANKS[s[i]], s[i + 1]) for i in range(0, len(s), 2)]


def _straight_high(ranks: set[int]) -> int:
    """Highest straight's top card among the ranks (ace also low), 0 if none."""
    r = set(ranks) | ({1} if 14 in ranks else set())
    for top in range(14, 4, -1):
        if all(t in r for t in range(top - 4, top + 1)):
            return top
    return 0


def evaluate(cards: list[tuple[int, str]]) -> tuple[int, tuple]:
    """Best hand category and tiebreak ranks of 3-7 cards (fewer than 5 cards: no straights/flushes)."""
    ranks = [r for r, _ in cards]
    cnt = Counter(ranks)
    by_suit: dict[str, list[int]] = {}
    for r, s in cards:
        by_suit.setdefault(s, []).append(r)
    flush = next((sorted(v, reverse=True) for v in by_suit.values() if len(v) >= 5), None)
    if flush:
        sf = _straight_high(set(flush))
        if sf:
            return 8, (sf,)
    groups = sorted(cnt.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    if groups[0][1] == 4:
        return 7, (groups[0][0],)
    if groups[0][1] == 3 and len(groups) > 1 and groups[1][1] >= 2:
        return 6, (groups[0][0], groups[1][0])
    if flush:
        return 5, tuple(flush[:5])
    st = _straight_high(set(ranks))
    if st:
        return 4, (st,)
    if groups[0][1] == 3:
        return 3, (groups[0][0],)
    if groups[0][1] == 2 and len(groups) > 1 and groups[1][1] == 2:
        return 2, (groups[0][0], groups[1][0])
    if groups[0][1] == 2:
        return 1, (groups[0][0],)
    return 0, tuple(sorted(ranks, reverse=True)[:5])


@lru_cache(maxsize=2_000_000)
def hand_features(hole: str | None, board: str | None) -> tuple:
    """Tuple in HS_COLS order (cached: many rows share hole cards and board)."""
    if not hole or "?" in hole or len(hole) != 4 or not board or len(board) < 6:
        return (np.nan,) * len(HS_COLS)
    h, b = _parse(hole), _parse(board)
    nb = len(b)
    cat, _ = evaluate(h + b)
    bcat, _ = evaluate(b)
    hr = sorted((r for r, _ in h), reverse=True)
    br = sorted({r for r, _ in b}, reverse=True)
    bcnt = Counter(r for r, _ in b)
    top = br[0]

    pocket = hr[0] == hr[1]
    matches = [r for r in hr if r in bcnt]
    pair_kind, kicker = 0, np.nan
    if pocket and hr[0] not in bcnt:
        pair_kind = 1 if hr[0] > top else 5
        if pair_kind == 1:
            kicker = float(hr[0])
    elif matches:
        m = max(matches)
        pos = br.index(m)
        pair_kind = 2 if pos == 0 else 3 if pos == 1 else 4
        if pair_kind == 2 and not pocket:
            other = [r for r in hr if r != m]
            kicker = float(other[0]) if other else np.nan
    is_set = float(pocket and bcnt.get(hr[0], 0) >= 1)
    trips = float(not pocket and any(bcnt.get(r, 0) >= 2 for r in hr))
    two_pair_both = float(not pocket and len(set(matches)) == 2)

    # draws
    suits_all = Counter(s for _, s in h + b)
    hole_suits = {s for _, s in h}
    made_flush = cat in (5, 8)
    fd = nfd = bdfd = nuts_flush = 0.0
    for s, n in suits_all.items():
        if s not in hole_suits:
            continue
        on_board = {r for r, ss in b if ss == s}
        best_missing = max(r for r in range(2, 15) if r not in on_board)
        holds_best = any(r == best_missing and ss == s for r, ss in h)
        if made_flush and n >= 5:
            nuts_flush = float(holds_best)
        if nb < 5 and n == 4 and not made_flush:
            fd = 1.0
            nfd = max(nfd, float(holds_best))
        if nb == 3 and n == 3:
            bdfd = 1.0
    outs = 0.0
    if nb < 5 and cat < 4:
        all_r = {r for r, _ in h + b}
        board_r = {r for r, _ in b}
        for add in range(2, 15):
            if add in all_r:
                continue
            if _straight_high(all_r | {add}) and not _straight_high(board_r | {add}):
                outs += 1
        outs = min(outs, 2.0)
    over = float(sum(r > top for r in hr)) if cat == 0 or (cat == 1 and pair_kind == 0) else 0.0

    return (float(cat), float(bcat), float(cat > bcat), float(pair_kind), kicker, is_set, trips, two_pair_both,
            fd, nfd, bdfd, outs, over, nuts_flush)


def hand_feature_matrix(holes, boards) -> np.ndarray:
    """rows x len(HS_COLS) float32 for parallel sequences of hole-card and board strings (None = unknown)."""
    return np.array([hand_features(h if isinstance(h, str) else None, b if isinstance(b, str) else None)
                     for h, b in zip(holes, boards)], dtype=np.float32).reshape(-1, len(HS_COLS))
