"""What-if explanations (task 7.5): poker_player.explain and the CLI's --explain / why."""

import pytest

from test_predict import have_models

pytestmark = pytest.mark.skipif(not have_models, reason="trained models not present")


@pytest.fixture(scope="module")
def P():
    from poker_player.predict import Predictor
    return Predictor()


def spot(**kw):
    from poker_player.predict import GameState
    base = dict(stakes="100NLH", big_blind=1, small_blind=0.5, players=[{"stack": 100}] * 6,
                actions=["p3 f", "p4 cbr 3", "p5 f", "p6 f", "p1 f"], hero_cards="Ts9s")
    return GameState(**{**base, **kw})


def test_whatifs_cover_each_input_and_drop_illegal_ones(P):
    from poker_player.explain import explain
    e = explain(P, spot(), vs_hands=["AsKd", "7c2d"])
    labels = {r["label"] for r in e["rows"]}
    groups = {r["group"] for r in e["rows"]}
    assert groups == {"cards", "you", "opponents", "stacks", "bet faced", "stakes"}
    assert "facing double the bet (p4 to 6)" in labels
    assert not any(lab.startswith("facing half") for lab in labels)      # 1.5 is below the legal minimum raise
    assert abs(sum(e["base"]["probs"]) - 1) < 1e-6
    for r in e["rows"]:
        assert abs(sum(r["delta"])) < 1e-6
        assert r["shift"] == pytest.approx(0.5 * sum(abs(x) for x in r["delta"]))
    rows = {r["label"]: r for r in e["rows"]}
    assert rows["with AsKd"]["delta"][0] < 0 < rows["with 7c2d"]["delta"][0]   # strong folds less, trash more


def test_stats_whatifs_only_when_stats_are_given(P):
    from poker_player.explain import explain
    labels = {r["label"] for r in explain(P, spot(hero_cards=None))["rows"]}
    assert "you: a new player (no history)" not in labels and "opponents: unknown players" not in labels
    assert not any(lab.startswith("without your cards") for lab in labels)
    st = {"vpip": 0.3, "pfr": 0.2, "hands_seen": 200}
    labels = {r["label"] for r in explain(P, spot(players=[{"stack": 100, "stats": st}] * 6))["rows"]}
    assert {"you: a new player (no history)", "opponents: unknown players"} <= labels


def test_cli_explain(capsys):
    from poker_player.cli import main
    main(["predict", "--actions", "p3 f, p4 cbr 3, p5 f, p6 f, p1 f", "--hero", "Ts9s", "--explain",
          "--vs-hands", "AsKd", "--reasons", "0"])
    out = capsys.readouterr().out
    assert "what changes the decision" in out and "with AsKd" in out and "[stakes]" in out


def test_play_why(monkeypatch, capsys):
    from poker_player.cli import main
    lines = iter(["p3 f", "p4 cbr 3", "hero QhQd", "why 7c2d", "why Qx2c", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["play", "--reasons", "0"]) == 0
    out = capsys.readouterr().out
    assert "with 7c2d" in out and "without your cards" in out
    assert "error:" in out                                   # Qx2c is not a hand
