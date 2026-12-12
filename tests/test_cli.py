import json

import pytest

from test_predict import have_models


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_predict_json_and_samples(capsys):
    from poker_player.cli import main
    assert main(["predict", "--actions", "p3 f, p4 f, p5 cbr 3", "--hero", "AhAd", "--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["player"] == 6 and d["used_cards"] and d["action_probs"]["fold"] < 0.01
    assert main(["predict", "--actions", "p3 f, p4 f, p5 cbr 3", "--samples", "20", "--json"]) == 0
    assert sum(r["count"] for r in json.loads(capsys.readouterr().out)) == 20


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_play_session(monkeypatch, capsys):
    from poker_player.cli import main
    lines = iter(["p3 cbr 3", "p4 f", "p5 f", "p6 f", "p1 f", "p2 cc", "p2 cc", "d db Ks8h4d", "hero AhKd", "?",
                  "a", "show", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["play", "--reasons", "0"]) == 0
    out = capsys.readouterr().out
    assert "street complete" in out and "error: 'p2 cc': nobody is to act" in out
    assert "card size head" in out and "added: p2 " in out


def test_bad_options_fail_cleanly(capsys):
    from poker_player.cli import main
    with pytest.raises(SystemExit):
        main(["predict", "--stakes", "5NLH"])


@pytest.mark.skipif(not have_models, reason="trained models not present")
@pytest.mark.parametrize("acts, notes", [
    # river bet called: the hand is over, not "deal the next card" (bug until 2026-12-12)
    (["p3 cc", "p1 cc", "p2 cc", "d db Ks8h4d", "p1 cc", "p2 cc", "p3 cc", "d db 2c", "p1 cc", "p2 cc", "p3 cc",
      "d db 7h", "p1 cbr 2", "p2 f", "p3 cc"], ["deal the flop", "deal the turn", "deal the river", "hand over"]),
    (["p3 f", "p1 f"], ["hand over"]),                                    # everyone folded to the big blind
    (["p3 cbr 100", "p1 f", "p2 cc"], ["hand over"]),                      # all-in called preflop
])
def test_play_says_when_the_hand_is_over(monkeypatch, capsys, acts, notes):
    from poker_player.cli import main
    lines = iter(acts + ["quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["play", "--players", "3", "--reasons", "0"]) == 0
    out = [l.strip() for l in capsys.readouterr().out.splitlines() if l.strip().startswith("(")]
    assert len(out) == len(notes) and all(n in o for n, o in zip(notes, out)), out
    assert "hand over" not in " ".join(out[:-1]) and "error" not in " ".join(out)
