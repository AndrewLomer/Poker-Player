import math

import numpy as np
import pandas as pd

from poker_player.features import (
    EVENT_COLS,
    PLAYER_STATS,
    STAT_DEF,
    hand_events,
    player_features,
    population_rates,
    prior_stats,
)


def rows(hand_idx, spec):
    """spec: (player, position, street, action, raises_before, to_call, is_pfa)"""
    return pd.DataFrame([dict(hand_idx=hand_idx, player=p, position=pos, street=st, action=a,
                              raises_this_street=r, to_call_bb=tc, is_preflop_aggressor=pfa)
                         for p, pos, st, a, r, tc, pfa in spec])


def test_hand_events_counts():
    dec = rows(0, [
        ("u", "UTG", "preflop", "call", 0, 1.0, False),   # limp
        ("h", "HJ", "preflop", "raise", 0, 1.0, False),   # iso-raise = open
        ("c", "CO", "preflop", "raise", 1, 4.0, False),   # 3-bet
        ("b", "BB", "preflop", "fold", 2, 11.0, False),
        ("u", "UTG", "preflop", "fold", 2, 11.0, False),
        ("h", "HJ", "preflop", "call", 2, 8.0, False),    # faces 3-bet, calls
        ("h", "HJ", "flop", "check", 0, 0.0, False),
        ("c", "CO", "flop", "bet", 0, 0.0, True),         # c-bet
        ("h", "HJ", "flop", "call", 1, 10.0, False),
    ])
    ev = hand_events(dec).set_index("player")
    assert ev.loc["u", ["hands", "vpip", "pfr", "limp_opp", "limp", "tb_opp"]].tolist() == [1, 1, 0, 1, 1, 0]
    assert ev.loc["h", ["vpip", "pfr", "limp_opp", "limp", "tb_opp", "f3b_opp", "f3b"]].tolist() == [1, 1, 1, 0, 0, 1, 0]
    assert ev.loc["h", ["cb_opp", "agg", "calls"]].tolist() == [0, 0, 1]
    assert ev.loc["c", ["limp_opp", "tb_opp", "tb", "cb_opp", "cb", "agg"]].tolist() == [0, 1, 1, 1, 1, 1]
    assert ev.loc["b", ["hands", "vpip", "limp_opp"]].tolist() == [1, 0, 0]  # BB never "limps"


def test_prior_stats_use_only_earlier_hands_and_shrink():
    # player a: hand 0 vpip, hand 1 no vpip, hand 2 ...; player b has one hand in between.
    ev = pd.DataFrame(0, index=range(4), columns=EVENT_COLS)
    ev.insert(0, "player", ["a", "b", "a", "a"])
    ev["hands"] = 1
    ev.loc[0, "vpip"] = 1
    ev.loc[2, "vpip"] = 0
    ev.loc[3, "vpip"] = 1  # the row's own hand must not count
    pop = {k: 0.25 for k in STAT_DEF}
    s = prior_stats(ev, pop)
    k = STAT_DEF["vpip"][2]
    assert s.loc[0, "vpip"] == np.float32(0.25) and s.loc[0, "hands_seen"] == 0  # no history -> population
    assert s.loc[1, "hands_seen"] == 0                                          # b's first hand
    assert math.isclose(s.loc[2, "vpip"], (1 + k * 0.25) / (1 + k), rel_tol=1e-6)
    assert math.isclose(s.loc[3, "vpip"], (1 + k * 0.25) / (2 + k), rel_tol=1e-6)
    assert s.loc[3, "hands_seen"] == 2
    assert population_rates(ev)["vpip"] == 0.5


def test_player_features_opponents_and_villain():
    pf = rows(0, [  # 3-handed walk: BB never acts but is dealt in
        ("btn", "BTN", "preflop", "fold", 0, 1.0, False),
        ("sb", "SB", "preflop", "fold", 0, 0.5, False),
    ])
    hu = rows(1, [
        ("a", "BTN/SB", "preflop", "raise", 0, 0.5, False),
        ("bb", "BB", "preflop", "call", 1, 2.0, False),
        ("bb", "BB", "flop", "check", 0, 0.0, False),
        ("a", "BTN/SB", "flop", "bet", 0, 0.0, True),
        ("bb", "BB", "flop", "call", 1, 3.0, False),
    ])
    dec = pd.concat([pf, hu], ignore_index=True)
    dealt = pd.DataFrame({"hand_idx": [0, 0, 0, 1, 1], "player": ["btn", "sb", "bbw", "a", "bb"]})
    for i, s in enumerate(PLAYER_STATS):
        dealt[s] = [10.0 + i, 20.0 + i, 30.0 + i, 40.0 + i, 50.0 + i]
    X = player_features(dec, dealt)
    # BTN: both blinds still in, including the BB who never acts
    assert X.loc[0, "hero_vpip"] == 10 and X.loc[0, "opp_vpip"] == 25 and math.isnan(X.loc[0, "vil_vpip"])
    # SB: BTN already folded, so only the walk BB is left -> also the villain
    assert X.loc[1, "opp_vpip"] == 30 and X.loc[1, "vil_vpip"] == 30
    # heads-up: BB facing the flop bet -> villain is the bettor
    assert X.loc[6, "hero_vpip"] == 50 and X.loc[6, "vil_vpip"] == 40 and X.loc[6, "opp_hands_seen"] == 47
    assert list(X.index) == list(dec.index) and X.dtypes.eq("float32").all()
