import math

import pandas as pd

from poker_player.features import board_features, BOARD_COLS, build_features, history_features, HISTORY_COLS, labels


def test_board_texture():
    f = dict(zip(BOARD_COLS, board_features("AhKhQh")))
    assert f["board_n"] == 3 and f["board_max_suit"] == 3 and f["board_straightiness"] == 3
    f = dict(zip(BOARD_COLS, board_features("7d7c2s9h")))
    assert f["board_max_rank_count"] == 2 and f["new_card_over"] == 1 and f["new_card_pairs"] == 0
    assert board_features(None)[0] == 0


def test_history_from_hero_seat():
    f = dict(zip(HISTORY_COLS, history_features("UTG:C HJ:R4.0 CO:C BTN:R12.0", "HJ")))
    assert f["last_aggressor_pos"] == "BTN" and f["last_raise_to_bb"] == 12.0
    assert f["last_raise_ratio"] == 3.0 and f["limpers"] == 1
    assert f["hero_acted_this_street"] == 1 and f["hero_raised_this_street"] == 1
    assert f["preflop_raises"] == 2 and math.isnan(f["hero_aggr_prev_street"])
    f = dict(zip(HISTORY_COLS, history_features("HJ:R3.0 BB:C / BB:X HJ:B4.0 BB:C / BB:X", "HJ")))
    assert f["hero_aggr_prev_street"] == 1 and f["checks_this_street"] == 1
    assert f["prev_streets_aggr_count"] == 2 and f["last_aggressor_pos"] == "none"


def test_build_features_dtypes():
    df = pd.DataFrame({
        "position": ["HJ", "BB"], "street": ["preflop", "flop"], "board": [None, "Ah7c2d"],
        "history": ["", "HJ:R3.0 BB:C /"], "site": ["FTP", "FTP"], "stakes": ["1000NLH"] * 2,
        "seat_count": [6, 6], "num_players": [6, 6], "num_active": [6, 2], "stack_bb": [100.0, 97.0],
        "eff_stack_bb": [100.0, 97.0], "pot_bb": [1.5, 6.5], "to_call_bb": [1.0, 0.0],
        "pot_odds": [0.4, 0.0], "spr": [66.0, 15.0], "raises_this_street": [0, 0],
        "is_preflop_aggressor": [False, False], "big_blind": [10.0, 10.0], "action": ["raise", "check"],
    })
    X = build_features(df)
    assert X["position"].dtype == "category" and X["stack_bb"].dtype == "float32"
    assert X.loc[1, "board_n"] == 3 and X.loc[0, "board_n"] == 0
    assert list(labels(df)) == [2, 1]


def test_history_heads_up_slash_in_position():
    f = dict(zip(HISTORY_COLS, history_features("BTN/SB:R3.0 BB:C / BB:X BTN/SB:B2.0", "BB")))
    assert f["last_aggressor_pos"] == "BTN/SB" and f["villain_aggr_prev_street"] == 1
    assert f["hero_acted_this_street"] == 1 and f["preflop_raises"] == 1


def test_ipoker_stacks_masked():
    """iPoker stacks are known only for players who go all-in later: they must never reach the features."""
    df = pd.DataFrame({
        "position": ["BB", "BB"], "street": ["preflop"] * 2, "board": [None, None], "history": ["", ""],
        "site": ["IPN", "PS"], "stakes": ["1000NLH"] * 2, "seat_count": [6, 6], "num_players": [6, 6],
        "num_active": [6, 6], "stack_bb": [5.0, 5.0], "eff_stack_bb": [5.0, 5.0], "pot_bb": [8.0, 8.0],
        "to_call_bb": [6.0, 6.0], "pot_odds": [0.4, 0.4], "spr": [0.6, 0.6], "raises_this_street": [1, 1],
        "is_preflop_aggressor": [False, False], "big_blind": [10.0, 10.0], "action": ["call", "call"],
    })
    X = build_features(df)
    for c in ["stack_bb", "eff_stack_bb", "spr", "call_is_allin"]:
        assert math.isnan(X.loc[0, c]) and not math.isnan(X.loc[1, c])
    assert X.loc[1, "call_is_allin"] == 1 and X.loc[0, "to_call_bb"] == 6.0
