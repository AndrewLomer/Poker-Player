from pathlib import Path

import numpy as np
import pytest

from poker_player.models import ipf

ROOT = Path(__file__).resolve().parents[1]
NEEDED = ["models/main/model.txt", "models/policy_v4/model.pt", "models/sizing_v2/model.txt",
          "models/sizing_cards_v1/cards.txt", "models/sizing_cards_post_v1/cards.txt", "models/traj_v9_sizes/model.pt",
          "models/seq_B2/model.pt", "models/population_v1.json"]
have_models = all((ROOT / p).exists() for p in NEEDED)


def test_ipf_matches_both_margins():
    rng = np.random.default_rng(0)
    n, C, K = 4, 169, 7
    P = rng.dirichlet(np.ones(K), n)
    R = rng.dirichlet(np.ones(C), n)
    r = rng.gamma(2.0, 1.0, (n, C, K))
    Q = ipf(P, R, r)
    assert np.allclose(Q.sum(2), 1)                                   # each hand: a distribution over sizes
    assert np.allclose((R[:, :, None] * Q).sum(1), P, atol=1e-6)      # range-weighted average = base sizes
    # with a flat tilt nothing changes
    assert np.allclose(ipf(P, R, np.ones((n, C, K))), P[:, None, :].repeat(C, 1))


def test_action_tokens_pot_fractions():
    from poker_player.seqnet import L, POS, parse
    T, A = parse("UTG:F CO:R3.0 BTN:C SB:F BB:C / BB:X CO:B4.5 BTN:R12.0", "BB")
    assert (T[:L - 8] == 0).all()                                     # right-aligned, padding first
    assert [POS[p - 1] for p in T[L - 8:, 0]] == ["UTG", "CO", "BTN", "SB", "BB", "BB", "CO", "BTN"]
    assert list(T[L - 8:, 2]) == [0] * 5 + [1] * 3 and list(T[L - 8:, 3]) == [0, 0, 0, 0, 1, 1, 0, 0]
    assert np.isclose(A[L - 7, 1], 3.0 / 1.5)                           # open to 3 into the blinds (1.5)
    assert np.isclose(A[L - 2, 1], 4.5 / 9.5)                           # flop bet 4.5 into 3 + 3 + 3 + 0.5
    assert np.isclose(A[L - 1, 1], 12.0 / 14.0)                         # raise to 12 into 9.5 + 4.5
    hu, _ = parse("BTN/SB:R2.5 BB:C", "BTN/SB")                         # heads-up: the button posts the small blind
    _, A2 = parse("BTN/SB:R2.5", "BB")
    assert np.isclose(A2[-1, 1], 2.0 / 1.5) and hu[-1, 3] == 0


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_neural_main_model_is_the_public_action_model():
    from poker_player.predict import Predictor
    net, gbm = Predictor(), Predictor(main_net=None)
    regs = [{"stack": 100, "stats": {"hands_seen": 1000}}] * 6        # players with history: the models agree
    for acts in ([], ["p3 f", "p4 cbr 3", "p5 f", "p6 cc", "p1 f", "p2 cc", "d db AhKd2c"]):
        a, b = (P.predict(state(actions=acts, players=regs), n_reasons=0) for P in (net, gbm))
        assert a.models["action"].startswith("models/seq_B2") and b.models["action"] == "models/main"
        assert np.isclose(sum(a.action_probs.values()), 1)
        assert max(abs(a.action_probs[k] - b.action_probs[k]) for k in a.action_probs) < 0.05  # same task
        assert a.sizes == b.sizes                                     # sizes do not depend on the action model


@pytest.fixture(scope="module")
def predictor():
    from poker_player.predict import Predictor
    return Predictor()


def state(**kw):
    from poker_player.predict import GameState
    base = dict(stakes="100NLH", big_blind=1, small_blind=0.5, players=[{"stack": 100}] * 6)
    return GameState(**{**base, **kw})


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_preflop_decision_is_consistent(predictor):
    d = predictor.predict(state(actions=["p3 f", "p4 f", "p5 cbr 3"]), mode="argmax")
    assert (d.player, d.position, d.street, d.to_call) == (6, "BTN", "preflop", 3.0)
    assert np.isclose(sum(d.action_probs.values()), 1) and np.isclose(sum(z["prob"] for z in d.sizes), 1)
    assert all(d.legal["min_raise_to"] <= z["raise_to"] <= d.legal["max_raise_to"] for z in d.sizes)
    assert d == predictor.predict(state(actions=["p3 f", "p4 f", "p5 cbr 3"]), mode="argmax")
    aa = predictor.predict(state(actions=["p3 f", "p4 f", "p5 cbr 3"], hero_cards="AhAd"), mode="argmax")
    assert aa.used_cards and aa.action_probs["fold"] < 0.01 and "traj_v9_sizes" in aa.models["action"]


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_no_fold_without_a_bet_and_heads_up_order(predictor):
    d = predictor.predict(state(actions=["p3 cc", "p4 f", "p5 f", "p6 f", "p1 cc"]))   # BB option
    assert d.position == "BB" and "fold" not in d.action_probs and set(d.action_probs) == {"check", "bet"}
    hu = predictor.predict(state(players=[{"stack": 100}] * 2))
    assert (hu.player, hu.position) == (2, "BTN/SB")                   # PHH heads-up: p2 is the button


@pytest.mark.skipif(not have_models, reason="trained models not present")
@pytest.mark.parametrize("kw, msg", [
    (dict(actions=["p1 cbr 3"]), "not to act"),
    (dict(actions=["p3 cbr 0.5"]), "below the minimum"),
    (dict(players=[{"stack": 100}] * 2, actions=["p2 cc", "p1 cc"]), "nobody is to act"),
    (dict(actions=["p3 f", "p4 f", "p5 f", "p6 f", "p1 cc", "p2 cc", "d db AhKd2c"], hero_cards="AhQs"),
     "already on the board"),
    # exact chips: the all-in for 31.55 leaves 0 and the hand waits for the showdown (the simulator's float table
    # once left 3.6e-15 behind, kept p2 in the betting and dealt this turn)
    (dict(players=[{"stack": v} for v in (52.7, 31.55, 32.5, 101, 96, 219.3)],
          actions=["p3 f", "p4 cbr 3", "p5 cc", "p6 f", "p1 f", "p2 cc", "d db Qh6d7d", "p2 cc", "p4 cbr 6.65", "p5 f",
                   "p2 cbr 28.55", "p4 cc", "d db Kd"]), "No board dealing is pending"),
])
def test_illegal_states_rejected(predictor, kw, msg):
    with pytest.raises(ValueError, match=msg):
        predictor.predict(state(**kw))


def test_schema_validation():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        state(actions=["p3 xx"])
    with pytest.raises(ValidationError):
        state(hero_cards="AhAh")
    with pytest.raises(ValidationError):
        state(stakes="5NLH")


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_postflop_cards_change_sizes_and_actions(predictor):
    from poker_player.sizing import POST_BET
    acts = ["p3 cbr 3", "p4 f", "p5 f", "p6 f", "p1 f", "p2 cc", "d db Ks8h4d", "p2 cc", "p3 cbr 4", "p2 cc",
            "d db 2c", "p2 cc", "p3 cc", "d db 7s", "p2 cc"]
    frac = np.array([0.33, 0.5, 0.7, 1.0, 1.5])

    def mean_frac(h):
        d = predictor.predict(state(actions=acts, hero_cards=h), mode="argmax")
        q = {z["bucket"]: z["prob"] for z in d.sizes}
        b = np.array([q.get(k, 0) for k in POST_BET])
        return d, b @ frac / b.sum()

    nuts, f_nuts = mean_frac("6h5h")                                   # straight
    _, f_weak = mean_frac("Kc9c")                                      # top pair, weak kicker
    base, _ = mean_frac(None)
    assert nuts.used_cards and "traj_v9_sizes (card size head" in nuts.models["size"]
    assert not base.used_cards and f_nuts > f_weak
    assert "traj_v9_sizes" in nuts.models["action"] and base.models["action"].startswith("models/seq_B2")
    air, _ = mean_frac("QhJc")
    assert nuts.action_probs["bet"] > base.action_probs["bet"] > air.action_probs["bet"]   # value bets, few bluffs


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_traj_actions_follow_hand_strength(predictor):
    acts = ["p3 cbr 3", "p4 f", "p5 f", "p6 f", "p1 f", "p2 cc", "d db Ks8h4d", "p2 cc", "p3 cbr 4"]   # BB vs c-bet
    p = {h: predictor.predict(state(actions=acts, hero_cards=h)).action_probs for h in ["8c8d", "AhKd", "QhJc"]}
    assert p["8c8d"]["fold"] < 0.05 and p["AhKd"]["fold"] < 0.1 and p["QhJc"]["fold"] > 0.5
    assert np.isclose(sum(p["QhJc"].values()), 1)
    checked = predictor.predict(state(actions=acts[:-1], hero_cards="7c7d"))       # BB first to act: no fold
    assert "fold" not in checked.action_probs


def test_unknown_stacks_only_on_ipoker():
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="only iPoker"):
        state(site="PS", players=[{"stack": None}] * 6)
    state(site="IPN", players=[{"stack": None}] * 6)


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_ipoker_unknown_stacks_change_only_amounts(predictor):
    """The models ignore iPoker stacks (features_v4), so an unknown stack gives the same probabilities; only the
    all-in amount and the raise cap are unknown."""
    acts = ["p3 f", "p4 f", "p5 cbr 3", "p6 f", "p1 f"]
    for hero in [None, "AhAd"]:
        a = predictor.predict(state(site="IPN", actions=acts, hero_cards=hero), mode="argmax", n_reasons=0)
        b = predictor.predict(state(site="IPN", actions=acts, hero_cards=hero, players=[{"stack": None}] * 6),
                              mode="argmax", n_reasons=0)
        assert a.action_probs == pytest.approx(b.action_probs)
        qa, qb = ({z["bucket"]: z for z in d.sizes} for d in (a, b))
        assert {k: z["prob"] for k, z in qa.items()} == pytest.approx({k: z["prob"] for k, z in qb.items()})
        assert qa["all-in"]["raise_to"] == 100 and qb["all-in"]["raise_to"] is None
        assert b.legal["max_raise_to"] is None and b.legal["min_raise_to"] == a.legal["min_raise_to"]


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_predict_batch_matches_predict(predictor):
    flop = ["p3 f", "p4 cbr 3", "p5 f", "p6 cc", "p1 f", "p2 cc", "d db AhKd2c"]
    S = [state(), state(actions=["p3 f"], hero_cards="AhAd"), state(actions=flop, hero_cards="QsQh"),
         state(actions=flop), state(actions=flop + ["p2 cc", "p4 cbr 5"], hero_cards="7c7d"),
         state(site="IPN", players=[{"stack": None}] * 6, actions=["p3 cbr 3"]), state(players=[{"stack": 100}] * 2)]
    one = [predictor.predict(s, mode="argmax", n_reasons=0) for s in S]
    for a, b in zip(one, predictor.predict_batch(S, mode="argmax")):
        assert (a.action, a.amount, a.models, a.legal) == (b.action, b.amount, b.models, b.legal)
        assert all(np.isclose(a.action_probs[k], b.action_probs[k], atol=1e-5) for k in a.action_probs)
        assert [z["raise_to"] for z in a.sizes] == [z["raise_to"] for z in b.sizes]
        assert np.allclose([z["prob"] for z in a.sizes], [z["prob"] for z in b.sizes], atol=1e-5)


@pytest.mark.skipif(not have_models or not (ROOT / "models/size_within_v1/quantiles.json").exists(),
                    reason="trained models not present")
def test_sampled_sizes_are_real_sizes_inside_the_bucket(predictor):
    """mode='sample': the amount is a real size drawn from the chosen bucket; argmax / `sizes`: its median."""
    from poker_player.sizing import size_bucket, SIZE_CLASSES
    s = state(players=[{"stack": 300}] * 6,
              actions=["p3 f", "p4 f", "p5 cbr 2.5", "p6 f", "p1 f", "p2 cc", "d db Qh7d2c", "p2 cc", "p5 cbr 3.5"])
    rng = np.random.default_rng(0)
    ds = predictor.predict_batch([s] * 400, mode="sample", rng=rng)
    raises = [d for d in ds if d.action == "raise" and d.size_bucket not in ("all-in",)]
    assert len(raises) > 20
    for d in raises:
        k = size_bucket(np.array([False]), np.array([d.amount]), np.array([d.amount]), np.array([3.5]),
                        np.array([5.5 + 3.5]), np.array([False]))[0]
        assert SIZE_CLASSES[k] == d.size_bucket or d.amount == d.legal["max_raise_to"]
    big = {d.amount for d in raises if d.size_bucket == "raise 3.25x+"}
    assert len(big) >= 3                                                       # not one fixed amount
    shown = {z["bucket"]: z["raise_to"] for z in predictor.predict(s, mode="argmax").sizes}
    med = predictor._within_value(SIZE_CLASSES.index("raise ~2-3x"), s.site, "flop", None)
    assert 2.6 <= med <= 2.9 and shown["raise ~2-3x"] == pytest.approx(med * 3.5, abs=0.01)   # median real size


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_sampled_amounts_are_rounded_like_real_ones(predictor):
    """size_rounding snaps sampled bet amounts to round numbers (PS: ~90% whole bb) without changing the bucket."""
    from poker_player.predict import GameState, Predictor

    raw = Predictor(size_rounding=None)
    acts = ["p3 f", "p4 f", "p5 cbr 3", "p6 f", "p1 f", "p2 cc", "d db 7s8h2c", "p2 cc"]       # BTN c-bet spot
    whole = raw_whole = n = 0
    for seed in range(120):
        st = GameState(site="PS", stakes="100NLH", big_blind=1, small_blind=0.5, players=[{"stack": 100}] * 6,
                       actions=acts)
        d, r = predictor.predict(st, seed=seed, n_reasons=0), raw.predict(st, seed=seed, n_reasons=0)
        assert (d.action, d.size_bucket) == (r.action, r.size_bucket)       # same draws, same bucket
        if d.action == "bet" and d.size_bucket != "all-in":
            n += 1
            whole += d.amount == round(d.amount)
            raw_whole += r.amount == round(r.amount)
            assert d.legal["min_raise_to"] <= d.amount <= d.legal["max_raise_to"]
    assert n > 50 and whole / n > 0.75 and raw_whole / n < 0.2
