import math

from poker_player.handstrength import HS_COLS, evaluate, hand_feature_matrix, hand_features, _parse


def f(hole, board):
    return dict(zip(HS_COLS, hand_features(hole, board)))


def test_evaluate_categories():
    assert evaluate(_parse("AhKhQhJhTh2c3d"))[0] == 8
    assert evaluate(_parse("AhAdAcAs2c"))[0] == 7
    assert evaluate(_parse("KhKdKc2s2c"))[0] == 6
    assert evaluate(_parse("Ah9h5h3h2h"))[0] == 5
    assert evaluate(_parse("Ah2d3c4s5c"))[0] == 4                 # wheel
    assert evaluate(_parse("7h7d7c"))[0] == 3
    assert evaluate(_parse("7h7d2c2sKd"))[0] == 2
    assert evaluate(_parse("7h7d2cKd"))[0] == 1
    assert evaluate(_parse("Ah9d5c3s2h"))[0] == 0


def test_pairs_and_kicker():
    tp = f("AhKd", "Ac7d2s")
    assert (tp["hs_cat"], tp["hs_pair_kind"], tp["hs_kicker"], tp["hs_improves"]) == (1, 2, 13, 1)
    assert f("QhQd", "Jc7d2s")["hs_pair_kind"] == 1 and f("QhQd", "Jc7d2s")["hs_kicker"] == 12
    assert f("5h5d", "Jc7d2s")["hs_pair_kind"] == 5
    assert f("7h6d", "Jc7d2s")["hs_pair_kind"] == 3
    assert f("2h6d", "Jc7d2s")["hs_pair_kind"] == 4
    board_pair = f("AhKd", "JcJd2s")
    assert board_pair["hs_cat"] == 1 and board_pair["hs_pair_kind"] == 0 and board_pair["hs_improves"] == 0
    assert board_pair["hs_overcards"] == 2


def test_sets_trips_two_pair():
    assert f("7h7c", "Jc7d2s")["hs_set"] == 1 and f("7h7c", "Jc7d2s")["hs_cat"] == 3
    assert f("Jh9c", "JcJd2s")["hs_trips"] == 1
    assert f("Jh7c", "Jc7d2s")["hs_two_pair_both"] == 1 and f("Jh7c", "Jc7d2s")["hs_cat"] == 2


def test_draws():
    nfd = f("AhTh", "Kh7h2s")
    assert (nfd["hs_flush_draw"], nfd["hs_nut_flush_draw"]) == (1, 1)
    assert f("9h8h", "Kh7h2s")["hs_nut_flush_draw"] == 0
    assert f("9d8c", "Th7s2h")["hs_straight_outs"] == 2            # open-ended: 6 or J
    assert f("9d8c", "Jh7s2h")["hs_straight_outs"] == 1            # gutshot: T
    assert f("9d8c", "Qh7s2h")["hs_straight_outs"] == 0            # needs T and J
    assert f("AhKh", "Qh7s2d")["hs_backdoor_fd"] == 1
    river = f("AhTh", "Kh7h2s3c4d")
    assert river["hs_flush_draw"] == 0 and river["hs_straight_outs"] == 0
    assert f("Ah2c", "Kh9h5h3h7c")["hs_nuts_flush"] == 1          # nut flush with the ace


def test_unknown_cards():
    assert all(math.isnan(v) for v in hand_features("????", "Ac7d2s"))
    assert all(math.isnan(v) for v in hand_features("AhKd", None))
    m = hand_feature_matrix(["AhKd", None], ["Ac7d2s", "Ac7d2s"])
    assert m.shape == (2, len(HS_COLS)) and math.isnan(m[1, 0])
