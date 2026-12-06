"""Public-information features for the main (no-cards) model.

Only what everyone at the table can see: position, stacks, pot, the action
history, the board, stakes, table size, site. Never hole cards or anything
about the action being predicted.

Memory: text columns become pandas `category`, numbers float32/int8. History
and board features are computed once per *unique* string and mapped back.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

# Fixed category levels so training and inference encode identically.
POSITIONS = ["SB", "BB", "UTG", "UTG+1", "UTG+2", "UTG+3", "UTG+4", "LJ", "HJ", "CO", "BTN", "BTN/SB"]
STREETS = ["preflop", "flop", "turn", "river"]
SITES = ["ABS", "FTP", "IPN", "ONG", "PS", "PTY"]
STAKES = ["25NLH", "50NLH", "100NLH", "200NLH", "400NLH", "600NLH", "1000NLH"]

ACTION_CLASSES = ["fold", "call", "raise"]  # call = check/call, raise = bet/raise
ACTION_TO_CLASS = {"fold": 0, "check": 1, "call": 1, "bet": 2, "raise": 2}

# Columns read from the decisions parquet (everything else is ignored).
INPUT_COLUMNS = [
    "player", "date", "position", "street", "board", "history", "site", "stakes", "seat_count",
    "num_players", "num_active", "stack_bb", "eff_stack_bb", "pot_bb", "to_call_bb", "pot_odds",
    "spr", "raises_this_street", "is_preflop_aggressor", "big_blind", "action",
]

CATEGORICAL = ["position", "street", "site", "stakes", "last_aggressor_pos"]

RANKS = {r: i for i, r in enumerate("23456789TJQKA", start=2)}


# ----------------------------------------------------------------------------- board
def board_features(board: str | None) -> tuple:
    """Texture of the visible board. Returns a fixed-length tuple (see BOARD_COLS)."""
    if not board:
        return (0,) + (np.nan,) * (len(BOARD_COLS) - 1)
    cards = [board[i:i + 2] for i in range(0, len(board), 2)]
    ranks = [RANKS[c[0]] for c in cards]
    suits = [c[1] for c in cards]
    rank_counts = sorted((ranks.count(r) for r in set(ranks)), reverse=True)
    max_suit = max(suits.count(s) for s in set(suits))
    uniq = set(ranks) | ({1} if 14 in ranks else set())  # ace also plays low
    straighty = max(sum(1 for r in range(lo, lo + 5) if r in uniq) for lo in range(1, 11))

    n = len(cards)
    if n > 3:  # what the newest card did
        prev_ranks, prev_suits = ranks[:-1], suits[:-1]
        new_r, new_s = ranks[-1], suits[-1]
        new_pairs = float(new_r in prev_ranks)
        new_flush = float(suits.count(new_s) >= 3 and prev_suits.count(new_s) == 2)
        new_over = float(new_r > max(prev_ranks))
    else:
        new_pairs = new_flush = new_over = np.nan
    return (
        n,
        float(rank_counts[0]),                       # 1 none, 2 paired, 3 trips, 4 quads
        float(rank_counts[0] >= 3 or (len(rank_counts) > 1 and rank_counts[1] >= 2)),  # two pair+
        float(max_suit),                             # 3+ = flush possible
        float(len(set(suits))),
        float(max(ranks)),
        float(sorted(ranks)[-2]) if n >= 2 else np.nan,
        float(sum(r >= 10 for r in ranks)),
        float(straighty),                            # 3+ = straight possible
        new_pairs, new_flush, new_over,
    )


BOARD_COLS = [
    "board_n", "board_max_rank_count", "board_two_pair_plus", "board_max_suit", "board_n_suits",
    "board_high", "board_second", "board_n_broadway", "board_straightiness",
    "new_card_pairs", "new_card_flush", "new_card_over",
]


# ----------------------------------------------------------------------------- history
def history_features(history: str | None, hero: str) -> tuple:
    """Features of the public action history before this decision, from hero's seat.

    History tokens look like 'HJ:R4.75 CO:F BTN:C / BB:X ...'; '/' separates streets.
    C = call, X = check, F = fold, B<to> = bet to, R<to> = raise to (in bb).
    """
    # Split on whitespace and use lone "/" tokens as street breaks (positions
    # like "BTN/SB" contain a slash too, so never split the raw string on "/").
    streets: list[list[str]] = [[]]
    for tok in (history or "").split():
        if tok == "/":
            streets.append([])
        else:
            streets[-1].append(tok)
    cur = streets[-1]
    prev_streets = streets[:-1]

    def parse(tok):
        pos, act = tok.split(":", 1)
        return pos, act[0], (float(act[1:]) if len(act) > 1 else np.nan)

    cur_p = [parse(t) for t in cur]
    prev_p = [[parse(t) for t in st] for st in prev_streets]

    # current street
    aggr = [(p, a, x) for p, a, x in cur_p if a in "RB"]
    last_aggr_pos = aggr[-1][0] if aggr else "none"
    last_raise_to = aggr[-1][2] if aggr else np.nan
    prev_raise_to = aggr[-2][2] if len(aggr) >= 2 else np.nan
    last_idx = max((i for i, (_, a, _) in enumerate(cur_p) if a in "RB"), default=-1)
    callers_since = sum(1 for _, a, _ in cur_p[last_idx + 1:] if a == "C")
    folds_since = sum(1 for _, a, _ in cur_p[last_idx + 1:] if a == "F")
    checks = sum(1 for _, a, _ in cur_p if a == "X")
    first_idx = min((i for i, (_, a, _) in enumerate(cur_p) if a in "RB"), default=len(cur_p))
    limpers = sum(1 for _, a, _ in cur_p[:first_idx] if a == "C") if len(streets) == 1 else 0
    hero_acted = any(p == hero for p, _, _ in cur_p)
    hero_raised = any(p == hero and a in "RB" for p, a, _ in cur_p)

    # previous streets
    prev_last_aggr = None
    for s in prev_p:
        for p, a, _ in s:
            if a in "RB":
                prev_last_aggr = p
        last_street_aggr = [p for p, a, _ in s if a in "RB"]
    prev_street_aggr = last_street_aggr[-1] if prev_p and last_street_aggr else None
    preflop_raises = sum(1 for _, a, _ in (prev_p[0] if prev_p else cur_p) if a == "R")
    prev_checked_through = float(bool(prev_p) and not any(a in "RB" for _, a, _ in prev_p[-1]))

    return (
        last_aggr_pos,
        last_raise_to,
        last_raise_to / prev_raise_to if prev_raise_to and prev_raise_to > 0 else np.nan,
        float(callers_since), float(folds_since), float(checks), float(limpers),
        float(hero_acted), float(hero_raised),
        float(prev_street_aggr == hero) if prev_p else np.nan,     # hero bet/raised last street
        float(prev_street_aggr is not None and prev_street_aggr != hero) if prev_p else np.nan,
        float(prev_last_aggr == hero) if prev_p else np.nan,       # hero = last aggressor in hand
        float(preflop_raises),
        prev_checked_through,
        float(sum(1 for s in prev_p for _, a, _ in s if a in "RB")),
    )


HISTORY_COLS = [
    "last_aggressor_pos", "last_raise_to_bb", "last_raise_ratio", "callers_since_raise",
    "folds_since_raise", "checks_this_street", "limpers", "hero_acted_this_street",
    "hero_raised_this_street", "hero_aggr_prev_street", "villain_aggr_prev_street",
    "hero_last_aggr_in_hand", "preflop_raises", "prev_street_checked_through", "prev_streets_aggr_count",
]


# ----------------------------------------------------------------------------- split
def player_bucket(players: pd.Series) -> pd.Series:
    """Stable 0-99 bucket per player id (crc32, not Python's salted hash)."""
    cats = players.astype("category")
    codes = np.array([zlib.crc32(str(p).encode()) % 100 for p in cats.cat.categories], dtype=np.int8)
    return pd.Series(codes[cats.cat.codes.to_numpy()], index=players.index)


# ----------------------------------------------------------------------------- main
def _map_unique(keys: pd.Series, fn, cols: list[str]) -> pd.DataFrame:
    """Apply fn once per unique key and broadcast back (keys may be a category)."""
    cat = keys.astype("category")
    table = pd.DataFrame([fn(k) for k in cat.cat.categories] or [fn(None)], columns=cols)  # all-NaN keys
    codes = cat.cat.codes.to_numpy()
    out = table.iloc[np.where(codes < 0, 0, codes)].reset_index(drop=True)
    if (codes < 0).any():  # NaN key (e.g. no board)
        empty = pd.DataFrame([fn(None)], columns=cols)
        out.loc[codes < 0, cols] = empty.iloc[0].values
    out.index = keys.index
    return out


STACK_DERIVED = ["stack_bb", "eff_stack_bb", "spr", "call_is_allin"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Decision rows -> model features (compact dtypes). Index preserved."""
    X = pd.DataFrame(index=df.index)
    X["position"] = pd.Categorical(df["position"].astype(str), categories=POSITIONS)
    X["street"] = pd.Categorical(df["street"].astype(str), categories=STREETS)
    X["site"] = pd.Categorical(df["site"].astype(str), categories=SITES)
    X["stakes"] = pd.Categorical(df["stakes"].astype(str), categories=STAKES)

    for c in ["stack_bb", "eff_stack_bb", "pot_bb", "to_call_bb", "pot_odds", "spr", "big_blind"]:
        X[c] = df[c].astype("float32")
    for c in ["num_players", "num_active", "raises_this_street", "seat_count"]:
        X[c] = df[c].astype("float32")
    X["is_preflop_aggressor"] = df["is_preflop_aggressor"].astype("float32")
    X["facing_bet"] = (df["to_call_bb"] > 0).astype("float32")
    X["to_call_frac_pot"] = (df["to_call_bb"] / df["pot_bb"]).astype("float32")
    X["call_is_allin"] = (df["to_call_bb"] >= df["stack_bb"]).astype("float32")
    # iPoker stacks are known only for players who later go all-in (never for a player who folds), so a
    # known stack leaks the action: treat every stack-derived feature as missing on iPoker (features_v4).
    ipn = (df["site"].astype(str) == "IPN").to_numpy()
    for c in STACK_DERIVED:
        X.loc[ipn, c] = np.nan

    B = _map_unique(df["board"], board_features, BOARD_COLS)
    for c in BOARD_COLS:
        X[c] = B[c].astype("float32")

    key = df["history"].astype(str) + "|" + df["position"].astype(str)
    H = _map_unique(key, lambda k: history_features(*(k or "|").rsplit("|", 1)), HISTORY_COLS)
    X["last_aggressor_pos"] = pd.Categorical(H["last_aggressor_pos"], categories=POSITIONS + ["none"])
    for c in HISTORY_COLS[1:]:
        X[c] = H[c].astype("float32")
    return X


def labels(df: pd.DataFrame) -> np.ndarray:
    return df["action"].astype(str).map(ACTION_TO_CLASS).to_numpy(dtype=np.int8)


# ----------------------------------------------------------------------------- player tendencies
# Per (hand, player) event counts. A stat is made / opportunities, both counted only over the
# player's EARLIER hands, then shrunk toward the population rate with a prior of K opportunities:
#   stat = (made + K * pop_rate) / (opportunities + K)
# so a player with no history gets the population average. AF = postflop (bets + raises) / calls.
EVENT_COLS = ["hands", "vpip", "pfr", "limp_opp", "limp", "tb_opp", "tb", "f3b_opp", "f3b",
              "cb_opp", "cb", "agg", "calls"]
STAT_DEF = {  # stat: (made, opportunities, K)
    "vpip": ("vpip", "hands", 10), "pfr": ("pfr", "hands", 10), "threebet": ("tb", "tb_opp", 10),
    "limp": ("limp", "limp_opp", 10), "fold_to_3bet": ("f3b", "f3b_opp", 5), "cbet": ("cb", "cb_opp", 5),
    "af": ("agg", "calls", 5),
}
PLAYER_STATS = list(STAT_DEF) + ["hands_seen"]
PLAYER_FEATURES = [f"{who}_{s}" for who in ("hero", "opp", "vil") for s in PLAYER_STATS]


def hand_events(dec: pd.DataFrame) -> pd.DataFrame:
    """Decision rows (in play order) -> one row per (hand_idx, player) that acted, with EVENT_COLS.

    Needs hand_idx, player, position, street, action, raises_this_street, to_call_bb,
    is_preflop_aggressor. raises_this_street counts raises before this decision (blinds excluded).
    """
    key = ["hand_idx", "player"]
    d = dec[key].reset_index(drop=True).copy()
    act = dec["action"].astype(str).to_numpy()
    street = dec["street"].astype(str).to_numpy()
    raises = dec["raises_this_street"].to_numpy()
    pre, flop = street == "preflop", street == "flop"
    aggressive = np.isin(act, ["bet", "raise"])

    def first(mask: np.ndarray) -> np.ndarray:
        """mask restricted to the first such row of each (hand, player)."""
        idx = d[mask].drop_duplicates(key).index
        out = np.zeros(len(d), dtype=bool)
        out[idx] = True
        return out

    ev = pd.DataFrame(0, index=d.index, columns=EVENT_COLS, dtype=np.int16)
    ev["hands"] = pre
    ev["vpip"] = pre & np.isin(act, ["call", "bet", "raise"])
    ev["pfr"] = pre & aggressive
    first_pre = first(pre)
    limp_opp = first_pre & (raises == 0) & (dec["position"].astype(str).to_numpy() != "BB")
    ev["limp_opp"], ev["limp"] = limp_opp, limp_opp & (act == "call")
    tb_opp = first(pre & (raises == 1))
    ev["tb_opp"], ev["tb"] = tb_opp, tb_opp & aggressive
    opened = d[pre & (raises == 0) & aggressive].drop_duplicates(key).assign(opener=True)
    is_opener = d.merge(opened, on=key, how="left")["opener"].fillna(False).to_numpy(dtype=bool)
    f3b_opp = first(pre & (raises == 2) & is_opener)
    ev["f3b_opp"], ev["f3b"] = f3b_opp, f3b_opp & (act == "fold")
    cb_opp = first(flop & dec["is_preflop_aggressor"].to_numpy(dtype=bool) & (raises == 0)
                   & (dec["to_call_bb"].to_numpy() == 0))
    ev["cb_opp"], ev["cb"] = cb_opp, cb_opp & (act == "bet")
    ev["agg"] = ~pre & aggressive
    ev["calls"] = ~pre & (act == "call")

    out = pd.concat([d, ev], axis=1).groupby(key, sort=False)[EVENT_COLS].sum()
    out[["hands", "vpip", "pfr"]] = out[["hands", "vpip", "pfr"]].clip(upper=1)
    return out.astype(np.int16).reset_index()


def population_rates(events: pd.DataFrame) -> dict[str, float]:
    """Pooled made / opportunities for each stat (the shrinkage target)."""
    s = events[EVENT_COLS].sum()
    return {name: float(s[m] / s[o]) if s[o] > 0 else 0.0 for name, (m, o, _) in STAT_DEF.items()}


def prior_stats(events: pd.DataFrame, pop: dict[str, float]) -> pd.DataFrame:
    """events: one row per (hand, player), ALREADY in time order. Returns PLAYER_STATS per row from
    that player's earlier rows only (the row's own hand is excluded), shrunk toward pop."""
    counts = events[EVENT_COLS].astype(np.int32)
    prior = counts.groupby(events["player"].to_numpy(), sort=False).cumsum() - counts
    out = pd.DataFrame(index=events.index)
    for name, (m, o, k) in STAT_DEF.items():
        out[name] = ((prior[m] + k * pop[name]) / (prior[o] + k)).astype(np.float32)
    out["hands_seen"] = prior["hands"].astype(np.float32)
    return out


def player_features(dec: pd.DataFrame, dealt: pd.DataFrame) -> pd.DataFrame:
    """Tendency features for each decision row (index preserved).

    dec: decision rows of ONE file in play order (hand_idx, player, action).
    dealt: one row per (hand_idx, player) for EVERY player dealt in (also those who never acted,
    e.g. the BB in a walk), with PLAYER_STATS from earlier hands (prior_stats).
    hero_* = acting player; opp_* = mean over opponents not folded before this decision;
    vil_* = the last bettor/raiser in the hand if still in and not hero, else the only opponent left.
    """
    key = ["hand_idx", "player"]
    d = pd.DataFrame({"hand_idx": dec["hand_idx"].to_numpy(), "player": dec["player"].astype(str).to_numpy(),
                      "action": dec["action"].astype(str).to_numpy()})
    d["r"] = np.arange(len(d))
    dl = dealt[key + PLAYER_STATS].copy()
    dl["player"] = dl["player"].astype(str)
    folds = d[d["action"] == "fold"].groupby(key)["r"].min().rename("fold_r").reset_index()
    dl = dl.merge(folds, on=key, how="left")
    dl["fold_r"] = dl["fold_r"].fillna(np.inf)

    out = pd.DataFrame(index=dec.index)
    hero = d[key].merge(dl, on=key, how="left")
    for s in PLAYER_STATS:
        out[f"hero_{s}"] = hero[s].to_numpy(np.float32)

    pairs = d[["hand_idx", "player", "r"]].rename(columns={"player": "hero"}).merge(dl, on="hand_idx")
    pairs = pairs[(pairs["player"] != pairs["hero"]) & (pairs["fold_r"] > pairs["r"])]
    opp = pairs.groupby("r")[PLAYER_STATS].mean().reindex(d["r"])
    for s in PLAYER_STATS:
        out[f"opp_{s}"] = opp[s].to_numpy(np.float32)

    aggr = d["player"].where(d["action"].isin(["bet", "raise"]))
    last = aggr.groupby(d["hand_idx"]).shift(1).groupby(d["hand_idx"]).ffill()
    pairs = pairs.assign(last=last.to_numpy()[pairs["r"].to_numpy()])
    n_opp = pairs.groupby("r")["player"].transform("size")
    vil = pairs[pairs["player"] == pairs["last"]]
    alone = pairs[(n_opp == 1) & ~pairs["r"].isin(vil["r"])]
    vil = pd.concat([vil, alone]).drop_duplicates("r").set_index("r").reindex(d["r"])
    for s in PLAYER_STATS:
        out[f"vil_{s}"] = vil[s].to_numpy(np.float32)
    return out
