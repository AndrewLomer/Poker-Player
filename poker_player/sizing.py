"""Bet-size buckets (task 1.2): one label per bet/raise decision, valid classes depend on the context.

    preflop raise     multiple of the bet faced (an unopened pot faces 1 bb, so an open to 3 bb = 3x)
    postflop bet      fraction of the pot before the bet
    postflop raise    multiple of the bet faced
    all-in            any context (the player has no chips left after the action)

Bet level faced = what the player had already put in this street + what they had to call
= amount_to - put_in + to_call (all in big blinds, straight from the decision rows).
"""

from __future__ import annotations

import numpy as np

PREFLOP = ["pre min (<=2x)", "pre ~2.5x", "pre ~3x", "pre ~3.5x", "pre ~4x", "pre 4.5x+"]
POST_BET = ["bet <40% pot", "bet ~50% pot", "bet ~70% pot", "bet ~pot", "bet overbet (>115%)"]
POST_RAISE = ["raise min (<=2x)", "raise ~2-3x", "raise 3.25x+"]
SIZE_CLASSES = PREFLOP + POST_BET + POST_RAISE + ["all-in"]
N_SIZES = len(SIZE_CLASSES)
ALLIN = N_SIZES - 1
PRE_EDGES = [2.05, 2.75, 3.25, 3.75, 4.5]       # upper edges of the first five preflop buckets
BET_EDGES = [0.4, 0.6, 0.85, 1.15]
RAISE_EDGES = [2.05, 3.25]
CONTEXTS = ["preflop", "postflop bet", "postflop raise"]


def context(is_preflop, facing_bet) -> np.ndarray:
    """0 preflop raise, 1 postflop bet (nothing to call), 2 postflop raise."""
    is_preflop, facing_bet = np.asarray(is_preflop, bool), np.asarray(facing_bet, bool)
    return np.where(is_preflop, 0, np.where(facing_bet, 2, 1)).astype(np.int8)


def size_bucket(is_preflop, amount_to, put_in, to_call, pot_before, is_allin) -> np.ndarray:
    """Bucket per bet/raise row (numpy arrays, big blinds). -1 where the size cannot be measured."""
    amount_to, put_in, to_call, pot_before = (np.asarray(a, float) for a in (amount_to, put_in, to_call, pot_before))
    ctx = context(is_preflop, to_call > 0)
    level = amount_to - put_in + to_call
    with np.errstate(divide="ignore", invalid="ignore"):
        mult = amount_to / level
        frac = put_in / pot_before
    out = np.full(len(amount_to), -1, np.int8)
    pre, bet, rai = ctx == 0, ctx == 1, ctx == 2
    ok_m, ok_f = np.isfinite(mult) & (level > 0), np.isfinite(frac) & (pot_before > 0)
    out[pre & ok_m] = np.searchsorted(PRE_EDGES, mult[pre & ok_m], side="right")
    out[bet & ok_f] = len(PREFLOP) + np.searchsorted(BET_EDGES, frac[bet & ok_f], side="right")
    out[rai & ok_m] = len(PREFLOP) + len(POST_BET) + np.searchsorted(RAISE_EDGES, mult[rai & ok_m], side="right")
    out[np.asarray(is_allin, bool)] = ALLIN
    return out


def valid_mask(ctx) -> np.ndarray:
    """rows x N_SIZES boolean: the classes possible in each row's context (all-in always)."""
    ctx = np.asarray(ctx)
    m = np.zeros((len(ctx), N_SIZES), bool)
    a, b = len(PREFLOP), len(PREFLOP) + len(POST_BET)
    m[ctx == 0, :a] = True
    m[ctx == 1, a:b] = True
    m[ctx == 2, b:ALLIN] = True
    m[:, ALLIN] = True
    return m


def renormalize(P, ctx) -> np.ndarray:
    """Zero the classes impossible in the row's context and rescale to sum 1."""
    P = np.where(valid_mask(ctx), P, 0.0)
    return P / P.sum(1, keepdims=True)


# ----------------------------------------------------------------------------- player sizing tendencies
# Per (hand, player) sums and counts of the player's own bet/raise sizes (all-ins excluded from the size
# means, counted for the all-in rate). A tendency uses ONLY the player's earlier hands and is shrunk toward
# the folder's population value with a prior of K observations:
#   mean-type:  (sum + K * pop_mean) / (n + K)        rate-type: (made + K * pop_rate) / (opps + K)
SIZE_EVENT_COLS = ["n_open", "s_open", "n_open_min", "n_rr", "s_rr", "n_bet", "s_bet", "n_praise", "s_praise",
                   "n_aggr", "n_allin"]
SIZE_STAT_DEF = {  # stat: (sum or made, count, K)
    "open_mult": ("s_open", "n_open", 5), "open_min_rate": ("n_open_min", "n_open", 5),
    "reraise_mult": ("s_rr", "n_rr", 5), "bet_frac": ("s_bet", "n_bet", 5),
    "postflop_raise_mult": ("s_praise", "n_praise", 5), "allin_rate": ("n_allin", "n_aggr", 10),
}
SIZE_STATS = list(SIZE_STAT_DEF) + ["opens_seen", "bets_seen"]
SIZE_FEATURES = [f"hero_{s}" for s in SIZE_STATS]


def size_events(dec):
    """Decision rows -> one row per (hand_id, player) that bet or raised, with SIZE_EVENT_COLS.
    Needs hand_id, player, street, action, raises_this_street, amount_to_bb, put_in_bb, to_call_bb, pot_bb,
    is_allin. Multiples are clipped to 10x and pot fractions to 3x so a typo-size cannot dominate a mean."""
    import pandas as pd

    act = dec["action"].astype(str).to_numpy()
    aggr = np.isin(act, ["bet", "raise"])
    d = dec[aggr]
    pre = d["street"].astype(str).to_numpy() == "preflop"
    allin = d["is_allin"].to_numpy(bool)
    amount, put_in, to_call, pot = (d[c].to_numpy(float) for c in ("amount_to_bb", "put_in_bb", "to_call_bb", "pot_bb"))
    level = amount - put_in + to_call
    with np.errstate(divide="ignore", invalid="ignore"):
        mult = np.clip(amount / level, 1, 10)
        frac = np.clip(put_in / pot, 0, 3)
    ok_m, ok_f = np.isfinite(mult) & (level > 0) & ~allin, np.isfinite(frac) & (pot > 0) & ~allin
    opened = pre & (d["raises_this_street"].to_numpy() == 0) & ok_m
    rr = pre & (d["raises_this_street"].to_numpy() > 0) & ok_m
    bet = ~pre & (to_call == 0) & ok_f
    praise = ~pre & (to_call > 0) & ok_m
    ev = pd.DataFrame({"hand_id": d["hand_id"].astype(str).to_numpy(), "player": d["player"].astype(str).to_numpy(),
                       "n_open": opened, "s_open": np.where(opened, mult, 0.0),
                       "n_open_min": opened & (mult <= PRE_EDGES[0]),
                       "n_rr": rr, "s_rr": np.where(rr, mult, 0.0), "n_bet": bet, "s_bet": np.where(bet, frac, 0.0),
                       "n_praise": praise, "s_praise": np.where(praise, mult, 0.0),
                       "n_aggr": True, "n_allin": allin})
    for c in SIZE_EVENT_COLS:
        ev[c] = ev[c].astype(np.float64)
    return ev.groupby(["hand_id", "player"], sort=False)[SIZE_EVENT_COLS].sum().reset_index()


def size_population(events) -> dict:
    s = events[SIZE_EVENT_COLS].sum()
    return {name: float(s[a] / s[n]) if s[n] > 0 else 0.0 for name, (a, n, _) in SIZE_STAT_DEF.items()}


def prior_size_stats(events, pop: dict):
    """events: one row per (hand, player) in TIME ORDER; stats from the player's earlier hands only."""
    import pandas as pd

    counts = events[SIZE_EVENT_COLS]
    prior = counts.groupby(events["player"].to_numpy(), sort=False).cumsum() - counts
    out = pd.DataFrame(index=events.index)
    for name, (a, n, k) in SIZE_STAT_DEF.items():
        out[name] = ((prior[a] + k * pop[name]) / (prior[n] + k)).astype(np.float32)
    out["opens_seen"] = prior["n_open"].astype(np.float32)
    out["bets_seen"] = prior["n_bet"].astype(np.float32)
    return out


# ----------------------------------------------------------------------------- hand-class features (preflop)
CARD_COLS = ["hand_class", "hand_pair", "hand_suited", "hand_high", "hand_low", "hand_equity"]


def card_features(cls: np.ndarray) -> np.ndarray:
    from poker_player.cards import CLASS_NAMES, RANKS, preflop_equity

    names = np.array(CLASS_NAMES)[cls]
    hi = np.array([RANKS.index(n[0]) for n in CLASS_NAMES], np.float32)[cls]
    lo = np.array([RANKS.index(n[1]) for n in CLASS_NAMES], np.float32)[cls]
    suited = np.char.endswith(names.astype(str), "s").astype(np.float32)
    return np.column_stack([cls.astype(np.float32), (hi == lo).astype(np.float32), suited, hi, lo,
                            preflop_equity()[cls].astype(np.float32)])
