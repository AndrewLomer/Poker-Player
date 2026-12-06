import numpy as np

from poker_player.cards import NAME_TO_CLASS
from poker_player.policy import apply_premium_rule, premium_rule_rows
from poker_player.sizing import ALLIN, N_SIZES, SIZE_CLASSES, renormalize, size_bucket, valid_mask


def name(i):
    return SIZE_CLASSES[i]


def test_preflop_buckets():
    # open to 3bb unopened (faces 1bb), min-raise to 2bb, 3-bet to 9 over an open to 3 (3x), BB raise to 4 over limps
    b = size_bucket(is_preflop=[1, 1, 1, 1], amount_to=[3, 2, 9, 4], put_in=[3, 2, 9, 3], to_call=[1, 1, 3, 0],
                    pot_before=[1.5, 1.5, 4.5, 3.5], is_allin=[0, 0, 0, 0])
    assert [name(i) for i in b] == ["pre ~3x", "pre min (<=2x)", "pre ~3x", "pre ~4x"]


def test_postflop_buckets_and_allin():
    # half-pot bet, pot bet, overbet, min-raise of a 4 bet (to 8), raise to 14 over 4, all-in bet
    b = size_bucket(is_preflop=[0] * 6, amount_to=[5, 10, 15, 8, 14, 7], put_in=[5, 10, 15, 8, 14, 7],
                    to_call=[0, 0, 0, 4, 4, 0], pot_before=[10, 10, 10, 14, 14, 10], is_allin=[0, 0, 0, 0, 0, 1])
    assert [name(i) for i in b] == ["bet ~50% pot", "bet ~pot", "bet overbet (>115%)", "raise min (<=2x)",
                                    "raise 3.25x+", "all-in"]


def test_valid_mask_and_renormalize():
    m = valid_mask([0, 1, 2])
    assert m.sum(1).tolist() == [7, 6, 4] and m[:, ALLIN].all()
    P = renormalize(np.full((3, N_SIZES), 1.0 / N_SIZES), [0, 1, 2])
    assert np.allclose(P.sum(1), 1) and (P[~m] == 0).all()


def test_premium_rule():
    pi = np.zeros((2, 169, 3))
    pi[:, :, 0] = 0.5
    pi[:, :, 1] = 0.1
    pi[:, :, 2] = 0.4
    aa, a72 = NAME_TO_CLASS["AA"], NAME_TO_CLASS["72o"]
    out = apply_premium_rule(pi, rows=np.array([True, False]))
    assert np.allclose(out[0, aa], [0, 0.2, 0.8]) and np.allclose(out[0, a72], pi[0, a72])
    assert np.allclose(out[1], pi[1]) and np.allclose(out.sum(2), 1)


def test_premium_rule_rows():
    cols = ["street", "hero_acted_this_street", "raises_this_street", "call_is_allin"]
    X = np.array([[0, 0, 0, 0], [0, 0, 1, np.nan], [0, 0, 1, 1], [0, 0, 2, 0], [0, 1, 1, 0], [1, 0, 0, 0]], float)
    assert premium_rule_rows(X, cols).tolist() == [True, True, False, False, False, False]


def test_size_stats_use_earlier_hands_only():
    import pandas as pd

    from poker_player.sizing import prior_size_stats, size_events, size_population

    # player p opens to 4bb in hand 1, to 2bb in hand 2 (min), bets 50% pot on the flop of hand 2;
    # q opens all-in in hand 3
    dec = pd.DataFrame({
        "hand_id": ["f/1/0", "f/1/1", "f/1/1", "f/1/2"], "player": ["p", "p", "p", "q"],
        "street": ["preflop", "preflop", "flop", "preflop"], "action": ["raise", "raise", "bet", "raise"],
        "raises_this_street": [0, 0, 0, 0], "amount_to_bb": [4.0, 2.0, 3.0, 50.0], "put_in_bb": [4.0, 2.0, 3.0, 50.0],
        "to_call_bb": [1.0, 1.0, 0.0, 1.0], "pot_bb": [1.5, 1.5, 6.0, 1.5], "is_allin": [False, False, False, True]})
    ev = size_events(dec)
    assert ev[["n_open", "s_open", "n_bet", "s_bet", "n_allin"]].sum().tolist() == [2, 6.0, 1, 0.5, 1]
    pop = size_population(ev)
    assert abs(pop["open_mult"] - 3.0) < 1e-9 and abs(pop["allin_rate"] - 1 / 4) < 1e-9
    S = prior_size_stats(ev, pop)
    # hand 1: nothing earlier -> population; hand 2: one earlier open at 4x -> (4 + 5*3) / (1 + 5)
    assert abs(S["open_mult"].iloc[0] - 3.0) < 1e-6 and S["opens_seen"].iloc[0] == 0
    assert abs(S["open_mult"].iloc[1] - 19 / 6) < 1e-6 and S["opens_seen"].iloc[1] == 1
    assert S["opens_seen"].iloc[2] == 0 and S["bets_seen"].iloc[1] == 0   # q has no history; p's own bet not counted
