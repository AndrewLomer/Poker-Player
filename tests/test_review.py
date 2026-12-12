"""Blind review tool (task 7.4): spot rendering, option text, scoring and the answer loop. No data or models."""

import importlib.util
import json
from pathlib import Path

import pytest

from poker_player.review import describe, render, round_bb, score, wilson

ROOT = Path(__file__).resolve().parents[1]

SPOT = dict(site="PS", stakes="100NLH", bb=1.0, sb=0.5, ante=0.0, stacks=[100, 100, 100, 80, 100, 100], seat=1,
            cards=None, actions=["p3 f", "p4 cbr 3", "p5 f", "p6 cc", "p1 f", "p2 cc", "d db 7s8h2c", "p2 cc",
                                 "p4 cbr 4", "p6 f"])


def test_render_shows_history_board_and_what_is_faced():
    text = render(SPOT)
    assert "Starting stacks: SB 100 bb, BB 100 bb, UTG 100 bb, HJ 80 bb, CO 100 bb, BTN 100 bb" in text
    assert "Preflop: UTG folds, HJ raises to 3 bb, CO folds, BTN calls 3 bb, SB folds, BB calls 2 bb" in text
    assert "Flop [7s 8h 2c]: BB checks, HJ bets 4 bb, BTN folds" in text
    assert "Pot 13.5 bb, BB to act with 97 bb behind, 4 bb to call" in text
    assert "cards not shown" in text
    assert "cards Ah Kd" in render(dict(SPOT, cards="AhKd"))


def test_heads_up_blinds_are_reversed_as_in_phh():
    hu = dict(SPOT, stacks=[50, 80], seat=1, actions=["p2 cc", "p1 cc", "d db 4d7hKh", "p1 cc"])
    text = render(hu)
    assert "Starting stacks: BB 50 bb, BTN/SB 80 bb" in text
    assert "Preflop: BTN/SB calls 0.5 bb, BB checks" in text
    assert "Pot 2 bb, BTN/SB to act with 79 bb behind, nothing to call" in text


def test_options_read_the_same_for_real_and_model_amounts():
    assert describe(SPOT, "f", None) == "fold"
    assert describe(SPOT, "cc", None) == "call 4 bb"
    assert describe(SPOT, "cbr", 11.7) == describe(SPOT, "cbr", 12.2) == "raise to 12 bb"
    assert describe(SPOT, "cbr", 97.0) == "raise to 97 bb (all-in)"
    before_bet = dict(SPOT, actions=SPOT["actions"][:8])         # flop, BB checked, HJ to act
    hj = dict(before_bet, seat=3)
    assert describe(hj, "cc", None) == "check"
    assert describe(hj, "cbr", 4.6) == "bet 5 bb (53% pot)"         # postflop: whole bb
    pre = dict(SPOT, actions=["p3 f"], seat=3)
    assert describe(pre, "cbr", 3.4) == "raise to 3.5 bb"           # preflop: half bb under 10 bb
    assert describe(pre, "cbr", 2.9) == describe(pre, "cbr", 3.1) == "raise to 3 bb"


def test_round_bb_grid():
    assert round_bb(2.6) == 2.5 and round_bb(2.6, preflop=False) == 3.0
    assert round_bb(23.4) == 23 and round_bb(77) == 75 and round_bb(0.2) == 0.5


def test_score_counts_picks_of_the_real_player():
    key = {f"s{i}": {"human": "a", "street": "flop" if i < 4 else "river", "site": "PS", "model_action": "bet"}
           for i in range(8)}
    answers = {"s0": "a", "s1": "a", "s2": "b", "s3": "t", "s4": "a", "s5": "b", "s6": "b", "s7": "t"}
    r = score(key, answers)
    assert r["all"]["answered"] == 8 and r["all"]["cant_tell"] == 2 and r["all"]["decided"] == 6
    assert r["all"]["picked_human"] == 3 and r["all"]["rate"] == 0.5
    assert r["street"]["flop"]["picked_human"] == 2 and r["street"]["river"]["picked_human"] == 1
    lo, hi = wilson(3, 6)
    assert lo < 0.5 < hi and r["all"]["ci_low"] == lo


def _script():
    spec = importlib.util.spec_from_file_location("review_hands", ROOT / "scripts" / "review_hands.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_review_loop_saves_undoes_and_resumes(tmp_path):
    rh = _script()
    spots = [dict(SPOT, id=f"s{i}", street="flop", a="fold", b="call 4 bb") for i in (1, 2, 3)]
    (tmp_path / "spots.json").write_text(json.dumps(spots))
    args = type("A", (), {"out": str(tmp_path)})()
    feed = iter(["a", "x", "b", "u", "t", "q"])
    shown = []
    rh.cmd_review(args, inp=lambda _: next(feed), out_fn=shown.append)
    assert json.loads((tmp_path / "answers.json").read_text()) == {"s1": "a", "s2": "t"}
    assert any("Type a, b, t, u or q." in s for s in shown)
    assert any("a) fold" in s and "b) call 4 bb" in s for s in shown)
    feed = iter(["b"])
    rh.cmd_review(args, inp=lambda _: next(feed), out_fn=shown.append)
    assert json.loads((tmp_path / "answers.json").read_text()) == {"s1": "a", "s2": "t", "s3": "b"}
    assert "All 3 answered" in shown[-1]


@pytest.mark.parametrize("acts", [[], ["p3 f", "p4 cbr 3"]])
def test_render_handles_any_point_preflop(acts):
    assert "Preflop:" in render(dict(SPOT, actions=acts, seat=len(acts) + 2))
