"""Poker spot checks for the inference API: behaviour any sensible imitation of 2009 cash players must show.

The log-loss metrics cannot catch some failures. traj_v4 scored well but let AA fold 10-43% preflop, because
the data barely pin down how often strong hands fold. These tests pin that and similar behaviour down, on
every site the API accepts, in a 100NL 6-max table of unknown players (100 bb stacks).

Bounds leave room around the current model (traj_v7_river; values measured 2026-12-07 in brackets, worst site)
while still failing on the kinds of error seen before (v4: AA vs a 3-bet folds 23-43%; v6: 15%; v5_mono: the river
nut straight folds 6-15% to a bet). iPoker (IPN) is usually the worst site: the card model never saw its data.
"""

from pathlib import Path

import pytest
import torch

from tests.test_predict import NEEDED

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not all((ROOT / p).exists() for p in NEEDED), reason="trained models not present")

SITES = ["ABS", "FTP", "IPN", "ONG", "PS", "PTY"]

PRE = {"UTG open": [], "CO open": ["p3 f", "p4 f"], "BTN vs CO open": ["p3 f", "p4 f", "p5 cbr 3"],
       "BB vs BTN open": ["p3 f", "p4 f", "p5 f", "p6 cbr 2.5", "p1 f"],
       "CO vs 3-bet": ["p3 f", "p4 f", "p5 cbr 3", "p6 cbr 10", "p1 f", "p2 f"]}
# single-raised pot, CO (p5) vs BB (p2), board K84 2 7: 65 is the nut straight, 88 a set, QJ air, 33 a weak pair
SRP = ["p3 f", "p4 f", "p5 cbr 3", "p6 f", "p1 f", "p2 cc"]
POST = {"flop vs c-bet": SRP + ["d db Kh8d4c", "p2 cc", "p5 cbr 4"],
        "river checked to": SRP + ["d db Kh8d4c", "p2 cc", "p5 cbr 4", "p2 cc", "d db 2s", "p2 cc", "p5 cc",
                                   "d db 7h", "p2 cc"],
        "river vs bet": SRP + ["d db Kh8d4c", "p2 cc", "p5 cbr 4", "p2 cc", "d db 2s", "p2 cc", "p5 cc", "d db 7h",
                               "p2 cc", "p5 cbr 9"]}
HANDS = {"AA": "AhAd", "KK": "KhKd", "AKo": "AhKd", "72o": "7h2d", "nuts": "6s5s", "set": "8h8s", "AK": "AsKd",
         "air": "QsJs", "33": "3h3c"}


@pytest.fixture(scope="module")
def P():
    from poker_player.predict import Predictor

    return Predictor()


def state(acts, hand=None, site="PS"):
    from poker_player.predict import GameState

    return GameState(site=site, stakes="100NLH", big_blind=1, small_blind=0.5, players=[{"stack": 100}] * 6,
                     actions=acts, hero_cards=HANDS[hand] if hand else None)


def probs(P, spot, hand, site):
    acts = PRE.get(spot) if spot in PRE else POST[spot]
    p = P.predict(state(acts, hand, site), n_reasons=0).action_probs
    return {"fold": p.get("fold", 0.0), "call": p.get("check", 0.0) + p.get("call", 0.0),
            "raise": p.get("bet", 0.0) + p.get("raise", 0.0)}


@pytest.mark.parametrize("site", SITES)
def test_premiums_rarely_fold_preflop(P, site):
    for spot in ["UTG open", "CO open", "BB vs BTN open"]:
        assert probs(P, spot, "AA", site)["fold"] < 0.02, spot           # [0.007]
    assert probs(P, "BTN vs CO open", "AA", site)["fold"] < 0.03          # [0.013]
    assert probs(P, "CO vs 3-bet", "AA", site)["fold"] < 0.10             # [0.049]
    assert probs(P, "CO vs 3-bet", "KK", site)["fold"] < 0.15             # [0.077]
    assert probs(P, "UTG open", "AKo", site)["fold"] < 0.12               # [0.067]


@pytest.mark.parametrize("site", SITES)
def test_trash_folds_preflop(P, site):
    for spot in ["UTG open", "CO open", "BTN vs CO open"]:
        assert probs(P, spot, "72o", site)["fold"] > 0.80, spot            # [0.865]


@pytest.mark.parametrize("site", SITES)
def test_preflop_folds_monotone_in_hand_strength(P, site):
    """No hand folds more often than one it dominates (trajnet.dominance_edges), in every preflop spot."""
    from poker_player.trajnet import dominance_edges, mono_penalty

    edges = dominance_edges()
    for spot, acts in PRE.items():
        x, *_ = P.features(state(acts, None, site))
        lp = torch.log(torch.as_tensor(P.traj_preflop.preflop(x)).float().clamp(min=1e-12))
        assert float(mono_penalty(lp, edges)[0]) < 0.01, spot             # [0.000]


@pytest.mark.parametrize("site", SITES)
def test_flop_defence_follows_hand_strength(P, site):
    assert probs(P, "flop vs c-bet", "set", site)["fold"] < 0.06          # [0.04]
    assert probs(P, "flop vs c-bet", "AK", site)["fold"] < 0.15           # [0.11]
    assert probs(P, "flop vs c-bet", "air", site)["fold"] > 0.65          # [0.76]


@pytest.mark.parametrize("site", SITES)
def test_river_value_bets_and_folds(P, site):
    checked = {h: probs(P, "river checked to", h, site) for h in ["nuts", "set", "AK", "air", "33"]}
    assert all(p["fold"] == 0.0 for p in checked.values())               # never fold when checking is free
    assert checked["nuts"]["raise"] > 0.90 and checked["set"]["raise"] > 0.90   # [0.95]
    assert checked["AK"]["raise"] > checked["air"]["raise"] + 0.3         # [0.83 vs 0.29]
    assert checked["33"]["raise"] < 0.25                                  # [0.11]
    facing = {h: probs(P, "river vs bet", h, site) for h in ["nuts", "air", "33"]}
    assert facing["air"]["fold"] > 0.85                                   # [0.94]
    assert facing["33"]["fold"] > 0.50                                    # [0.65]



@pytest.mark.parametrize("site", SITES)
def test_strong_river_hands_rarely_fold(P, site):
    """Facing a river bet the nut straight and a set almost never fold, and stronger made hands fold no more often than
    weaker ones (traj_v7_river's river monotonicity penalty; v5_mono folded the nuts 6-15%)."""
    f = {h: probs(P, "river vs bet", h, site)["fold"] for h in ["nuts", "set", "AK"]}
    assert f["nuts"] < 0.05                                               # [0.03 IPN, <= 0.01 elsewhere]
    assert f["set"] < 0.08                                                # [0.05 IPN, <= 0.02 elsewhere]
    assert f["nuts"] <= f["set"] <= f["AK"]
