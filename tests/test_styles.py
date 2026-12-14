"""Real-data player styles (tasks 6.3 / 10.2): poker_player.styles, CLI --style / --styles / play 'style', simulator
seats."""

import numpy as np
import pytest

from test_predict import have_models


def test_presets_are_valid_player_stats_and_ordered():
    from poker_player.predict import PlayerStats
    from poker_player.styles import classify, names, style_stats
    assert names() == ["tight-aggressive", "tight-passive", "loose-aggressive", "loose-passive", "maniac"]
    s = {n: style_stats(n, "PS", "100NLH") for n in names()}
    for n, st in s.items():
        PlayerStats(**st)                                                    # in range for the API
        assert st["hands_seen"] == 1000 and st["opens_seen"] > 0
        assert classify(st) == n                                             # a preset classifies as itself
    assert s["tight-aggressive"]["vpip"] < s["loose-aggressive"]["vpip"] < s["loose-passive"]["vpip"]
    assert s["loose-passive"]["limp"] > 0.3 > s["tight-aggressive"]["limp"]
    assert s["maniac"]["pfr"] > s["loose-aggressive"]["pfr"] > s["tight-passive"]["pfr"]
    assert style_stats("maniac", "XX", "1NLH") == style_stats("maniac")      # unknown folder: pooled preset
    with pytest.raises(ValueError):
        style_stats("rock")


def test_style_profiles_seat_fixed_styles():
    from poker_player.features import EVENT_COLS
    from poker_player.sim import History, Profiles, Table
    from poker_player.styles import style_stats
    seats = ["tight-aggressive", "loose-passive", "tight-aggressive", "maniac", "tight-passive", "loose-aggressive"]
    prof = Profiles.from_styles(seats, "PS", "100NLH", hands=1000)
    assert list(prof.player) == list(dict.fromkeys(seats))
    assert prof.ev[:, EVENT_COLS.index("hands")].tolist() == [1000.0] * 5
    pop = style_stats("tight-aggressive")                                    # any population will do here
    hist = History({k: v for k, v in pop.items() if not k.endswith("_seen")})
    index = {n: k for k, n in enumerate(prof.player)}
    t = Table(0, 6, "PS", "100NLH", 100, np.random.default_rng(0), hist, prof, seat_profiles=[index[x] for x in seats])
    for k, name in enumerate(t.names):
        s, want = hist.stats(name), style_stats(seats[k], "PS", "100NLH")
        assert s["hands_seen"] == 1000
        assert s["vpip"] == pytest.approx(want["vpip"], abs=0.01)           # history = the style's real counts
        assert s["limp"] == pytest.approx(want["limp"], abs=0.02)
    assert t.left == [10 ** 9] * 6                                           # styles never leave the table


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_cli_styles(capsys, monkeypatch):
    import json

    from poker_player.cli import main
    acts = "p3 f, p4 f, p5 cbr 3, p6 f, p1 f"
    fold = {}
    for st in ("tight-aggressive", "loose-passive"):
        assert main(["predict", "--actions", acts, "--styles", f"?,{st},?,?,?,?", "--reasons", "0", "--json"]) == 0
        fold[st] = json.loads(capsys.readouterr().out)["action_probs"]["fold"]
    assert fold["tight-aggressive"] > fold["loose-passive"] + 0.2           # the BB defends far more as a fish
    assert main(["predict", "--actions", acts, "--styles", "?,?", "--reasons", "0"]) == 2
    assert main(["predict", "--actions", acts, "--style", "rock", "--reasons", "0"]) == 2
    lines = iter(["style", "style p2 loose-passive", "style p9 maniac", "style p2 -", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    capsys.readouterr()
    assert main(["play", "--reasons", "0"]) == 0
    out = capsys.readouterr().out
    assert "styles: tight-aggressive" in out and "p2: loose-passive" in out and "p2: unknown player" in out
    assert "error: usage: style pN NAME" in out
