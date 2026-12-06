"""Rules applied on top of the learned preflop policy pi(fold, call, raise | hand class, spot).

Premium rule: the data cannot tell how often strong hands fold preflop where few hands reach showdown
(shown rows only pin down play rate x shown rate; see CLAUDE.md), and the learned policy lets AA "fold"
~13% unopened. Real players essentially never fold these hands before any all-in, so their fold share is
set to 0 and given to call/raise in proportion. This is a PRIOR, not learned from the data. It is not
applied facing an all-in (there the data identify play directly, and e.g. KK calls ~86%), nor facing a
4-bet or more, where folding QQ/JJ/AK is real behavior.
"""

from __future__ import annotations

import numpy as np

from poker_player.cards import NAME_TO_CLASS

PREMIUM = ["AA", "KK", "QQ", "JJ", "AKs", "AKo"]
PREMIUM_IDX = np.array([NAME_TO_CLASS[h] for h in PREMIUM])


def premium_rule_rows(X: np.ndarray, cols: list[str]) -> np.ndarray:
    """Rows where the rule applies: preflop, the player's first decision, facing at most one raise
    (unopened, BB option, or facing an open), and calling would not put them all in."""
    c = {k: X[:, cols.index(k)] for k in ("street", "hero_acted_this_street", "raises_this_street", "call_is_allin")}
    return ((c["street"] == 0) & (c["hero_acted_this_street"] == 0) & (c["raises_this_street"] <= 1)
            & (np.nan_to_num(c["call_is_allin"], nan=0.0) != 1))


def apply_premium_rule(pi: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """pi: rows x 169 x 3 (fold, call/check, raise). Returns a copy with fold = 0 for premium hands on
    `rows` (bool mask; None = all rows); their call/raise keep their ratio."""
    out = np.array(pi, dtype=float, copy=True)
    r = np.ones(len(out), bool) if rows is None else np.asarray(rows, bool)
    sub = out[np.ix_(r, PREMIUM_IDX)]                          # n x 6 x 3
    keep = sub[:, :, 1:]
    tot = keep.sum(2, keepdims=True)
    even = np.full_like(keep, 0.5)                             # a hand with call = raise = 0: split evenly
    sub[:, :, 1:] = np.where(tot > 0, keep / np.where(tot > 0, tot, 1), even)
    sub[:, :, 0] = 0.0
    out[np.ix_(r, PREMIUM_IDX)] = sub
    return out
