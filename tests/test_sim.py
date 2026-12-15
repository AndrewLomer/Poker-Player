from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
have_models = all((ROOT / p).exists() for p in ["models/main/model.txt", "models/traj_v9_sizes/model.pt",
                                                 "models/seq_B2/model.pt", "models/sizing_v2/model.txt"])


def test_stakes_and_history_shrinkage():
    from poker_player.sim import History, stakes_big_blind
    assert stakes_big_blind("100NLH") == 1.0 and stakes_big_blind("25NLH") == 0.25
    pop = {"vpip": 0.3, "pfr": 0.2, "threebet": 0.05, "limp": 0.1, "fold_to_3bet": 0.5, "cbet": 0.6, "af": 2.0,
           "open_mult": 3.0, "open_min_rate": 0.1, "reraise_mult": 3.0, "bet_frac": 0.6, "postflop_raise_mult": 3.0,
           "allin_rate": 0.05}
    h = History(pop)
    s = h.stats("new")
    assert s["hands_seen"] == 0 and s["vpip"] == pytest.approx(0.3)          # no history: the population value


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_simulated_hands_are_complete_and_zero_sum(tmp_path):
    from pokerkit import HandHistory

    from poker_player.predict import Predictor
    from poker_player.sim import STAT_ROW_COLS, History, phh, simulate, table_stats
    P = Predictor()
    out = list(simulate(P, "PS", "100NLH", n_players=6, hands=24, tables=8, seed=1))
    hands = [h for h, _ in out]
    assert len(hands) == 24 and sorted({h["table"] for h in hands}) == list(range(8))
    for h, rows in out:
        assert abs(sum(h["net"])) < 1e-6 and h["mismatches"] == 0                # chips conserved, no rake
        assert rows and all(r["hand_id"] == h["hand_id"] for r in rows)
    # hands load with pokerkit and replay to the same result
    text = "\n".join(phh(h, "PS", "100NLH", k + 1) for k, h in enumerate(hands))
    (tmp_path / "x.phhs").write_text(text)
    with open(tmp_path / "x.phhs", "rb") as f:
        loaded = list(HandHistory.load_all(f))
    assert len(loaded) == 24
    for hh in loaded:                                                             # load_all order is not file order
        h = hands[hh.hand - 1]
        *_, last = hh
        assert np.allclose([float(v) - s for v, s in zip(last.stacks, h["stacks"])], h["net"])
    # histories accumulate from the hands played
    dec = pd.DataFrame([r for _, rows in out for r in rows])
    hist = History(P.population["by_site_stakes"]["PS|100NLH"])
    hist.update(dec[STAT_ROW_COLS])
    seen = [hist.stats(p)["hands_seen"] for p in hands[0]["players"]]
    assert all(v >= 1 for v in seen)
    s = table_stats(dec, min_hands=1)
    assert s["hands"] == 24 and 0 < s["stats"]["vpip"] < 1


def test_profiles_seat_real_players_and_rotate(tmp_path):
    """Seats take profiles (seeded history), sessions end and new profiles sit down."""
    from poker_player.features import EVENT_COLS
    from poker_player.sim import History, Profiles, Table
    from poker_player.sizing import SIZE_EVENT_COLS
    ev = {c: [0.0, 0.0] for c in EVENT_COLS}
    ev["hands"], ev["vpip"] = [1000.0, 400.0], [100.0, 200.0]                 # a nit and a loose player
    df = pd.DataFrame({"player": ["nit", "fish"], **ev, **{c: [0.0, 0.0] for c in SIZE_EVENT_COLS},
                       "weight": [1, 1]})
    df.to_parquet(tmp_path / "profiles.parquet")
    np.save(tmp_path / "sessions.npy", np.array([2]))
    pd.DataFrame({"player": ["nit", "nit", "fish"], "stack_bb": np.array([100, 120, 25], np.float32)}).to_parquet(
        tmp_path / "stacks.parquet")
    prof = Profiles(tmp_path)
    pop = {"vpip": 0.3, "pfr": 0.2, "threebet": 0.05, "limp": 0.1, "fold_to_3bet": 0.5, "cbet": 0.6, "af": 2.0,
           "open_mult": 3.0, "open_min_rate": 0.1, "reraise_mult": 3.0, "bet_frac": 0.6, "postflop_raise_mult": 3.0,
           "allin_rate": 0.05}
    hist = History(pop)
    t = Table(0, 6, "PS", "100NLH", 100, np.random.default_rng(0), hist, prof, real_stacks=True)
    assert all(j in (0, 1) for j in t.profile) and len(set(t.names)) == 6
    for name, j in zip(t.names, t.profile):
        s = hist.stats(name)
        assert s["hands_seen"] <= (1000, 400)[j]
        if s["hands_seen"] > 50:                                               # the seeded rate shows through
            assert (s["vpip"] < 0.2) == (j == 0)
    first = list(t.names)
    t.start_hand()
    for j, v in zip(t.order_profile, t.stacks):                              # each player's own real stacks
        assert v in ((100.0, 120.0), (25.0,))[j]
    assert list(t.st.stacks) == [v - b for v, b in zip(t.stacks, [0.5, 1] + [0] * 4)]
    t.start_hand()                                                             # session length 2: everyone leaves
    t.start_hand()
    assert not set(t.names) & set(first) and t.joined == 12


def test_profiles_seat_whole_real_sessions(tmp_path):
    """With sessions.parquet a seat takes a real session: its player, their history at that point, its length; the
    first session of a table is joined part-way (drawn ~ length)."""
    from poker_player.features import EVENT_COLS
    from poker_player.sim import Profiles
    from poker_player.sizing import SIZE_EVENT_COLS
    df = pd.DataFrame({"player": ["reg", "fish"], **{c: [1000.0, 5.0] for c in EVENT_COLS},
                       **{c: [0.0, 0.0] for c in SIZE_EVENT_COLS}, "weight": [995, 5]})
    df.to_parquet(tmp_path / "profiles.parquet")
    np.save(tmp_path / "sessions.npy", np.array([5, 995]))
    pd.DataFrame({"player": ["fish", "reg"], "start_seen": [0, 0], "length": [5, 995], "total": [5, 1000]}).to_parquet(
        tmp_path / "sessions.parquet")
    prof = Profiles(tmp_path)
    rng = np.random.default_rng(0)
    fresh = [prof.draw(rng) for _ in range(400)]
    assert {(prof.player[j], u, n) for j, u, n in fresh} == {("fish", 0.0, 5), ("reg", 0.0, 995)}
    first = [prof.draw(rng, first=True) for _ in range(400)]
    assert sum(prof.player[j] == "reg" for j, _, _ in first) > 380                  # ~ length: the reg is seated
    assert all(n <= (5, 995)[prof.player[j] == "reg"] and 0 <= u < 1 for j, u, n in first)


def test_profile_history_is_a_random_subset_of_real_hands(tmp_path):
    """A seated profile starts with whole event counts drawn from a share u of its real hands (as a real player's
    earlier hands are), not the month's counts scaled by u: made <= opportunities, integers, mean ~ u x counts."""
    from poker_player.features import EVENT_COLS
    from poker_player.sim import Profiles
    from poker_player.sizing import SIZE_EVENT_COLS
    ev = dict(hands=1000, vpip=300, pfr=180, limp_opp=600, limp=90, tb_opp=200, tb=12, f3b_opp=40, f3b=18, cb_opp=150,
              cb=100, agg=500, calls=250)
    sz = dict(n_open=150, s_open=480.0, n_open_min=15, n_rr=12, s_rr=38.4, n_bet=300, s_bet=180.0, n_praise=40,
              s_praise=124.0, n_aggr=520, n_allin=26)
    pd.DataFrame({"player": ["p"], **{c: [float(ev[c])] for c in EVENT_COLS}, **{c: [float(sz[c])] for c in SIZE_EVENT_COLS},
                  "weight": [1]}).to_parquet(tmp_path / "profiles.parquet")
    np.save(tmp_path / "sessions.npy", np.array([5]))
    prof, rng = Profiles(tmp_path), np.random.default_rng(0)
    draws = [prof.history(0, 0.1, rng) for _ in range(2000)]
    E = pd.DataFrame([d[0] for d in draws], columns=EVENT_COLS)
    Z = pd.DataFrame([d[1] for d in draws], columns=SIZE_EVENT_COLS)
    assert (E == E.round()).all().all() and (E >= 0).all().all()
    for made, opp in (("vpip", "hands"), ("pfr", "hands"), ("limp", "limp_opp"), ("tb", "tb_opp"), ("f3b", "f3b_opp"),
                      ("cb", "cb_opp"), ("limp_opp", "hands"), ("f3b_opp", "hands")):
        assert (E[made] <= E[opp]).all()
    assert (Z.n_open_min <= Z.n_open).all() and (Z.n_allin <= Z.n_aggr).all()
    for c in EVENT_COLS:                                                       # unbiased: mean = u x the month's counts
        assert E[c].mean() == pytest.approx(0.1 * ev[c], rel=0.05)
    assert (E.f3b_opp == 0).mean() > 0.005                                     # small samples really can be empty
    assert prof.history(0, 0.0, rng)[0].sum() == 0 and prof.history(0, 1.0, rng)[0][0] == 1000


def test_blinds_follow_the_real_stakes():
    """Small blind = half the big blind, except 25NL: $0.10/$0.25 on every site in the data (FTP, PS, PTY)."""
    import numpy as np

    from poker_player.cli import _default_sb
    from poker_player.sim import Table, stakes_big_blind, stakes_small_blind
    assert (stakes_small_blind("25NLH"), stakes_big_blind("25NLH")) == (0.10, 0.25)
    assert [stakes_small_blind(s) for s in ("50NLH", "100NLH", "1000NLH")] == [0.25, 0.5, 5.0]
    t = Table(0, 6, "PS", "25NLH", 100, np.random.default_rng(0))
    t.start_hand()
    assert sorted(float(b) for b in t.st.bets)[-2:] == [0.10, 0.25]           # posted blinds
    a = type("A", (), {"bb": 1.0, "stakes": "25NLH"})()
    assert abs(_default_sb(a) - 0.4) < 1e-12
    a.stakes = "100NLH"
    assert _default_sb(a) == 0.5
