import json
import re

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


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_play_cards_stay_for_the_whole_hand(monkeypatch, capsys):
    """'cards pN' keeps a player's cards across actions and streets; plain 'hero' is for one decision."""
    from poker_player.cli import main
    lines = iter(["cards p5 Js9s", "cards p4 Js2c", "cards p9 AhKd", "p3 f", "p4 cbr 3", "?", "p5 cc", "p6 f",
                  "p1 f", "p2 f", "d db 9s8h2d", "d db 9h8c2s", "p4 cc", "?", "cards", "reset", "cards", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["play", "--reasons", "0"]) == 0
    out = capsys.readouterr().out
    assert "Js already given to another player" in out and "usage: cards pN" in out
    assert "error: 9s already in a player's cards" in out
    preds = [b for b in out.split("\n") if b.startswith("p5 (")]
    assert len(preds) == 2 and all("[uses hero cards]" in b for b in preds), preds
    assert "p5 Js9s" in out and "(no cards set)" in out


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_play_show_lists_stacks_and_pot(monkeypatch, capsys):
    from poker_player.cli import main
    lines = iter(["p3 cbr 30", "p4 f", "p1 cc", "p2 cbr 100", "p3 cbr 977", "p1 f", "p2 cc", "show", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["play", "--players", "4", "--stacks", "1000,960,977,1000", "--bb", "10", "--reasons", "0"]) == 0
    rows = [r.split() for r in capsys.readouterr().out.splitlines() if r.startswith(("  p", "  pot"))][-5:]
    assert rows[1][:4] == ["p2", "BB", "stack", "0"] and "(all-in)" in rows[1]      # called 960 all-in
    assert rows[2][:4] == ["p3", "CO", "stack", "17"]                                    # 17 uncalled chips back
    assert rows[0][-1] == "(folded)" and rows[4] == ["pot", "1950"]
    lines = iter(["p3 f", "p4 f", "p5 f", "p6 cc", "p1 cc", "p2 cc", "d db Ks8h4d", "show", "auto", "quit"])
    assert main(["play", "--reasons", "0"]) == 0
    out = capsys.readouterr().out
    assert "pot 3  board Ks8h4d" in out
    assert all(re.search(r"\(\d+%\)", r) for r in out.splitlines() if re.match(r"  p\d \(\w+\) (checks|bets)", r))


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_play_prompt_names_the_player_to_act(monkeypatch, capsys):
    """The prompt says who acts (position, amount to call) or what the hand needs; 'f' / 'cc' / 'cbr X' alone act
    for that player."""
    from poker_player.cli import main
    prompts = []
    lines = iter(["cbr 3", "f", "f", "f", "cc", "p2 cc", "d db Ks8h4d", "cc", "show", "reset", "quit"])

    def fake_input(prompt):
        prompts.append(prompt.split("] ", 1)[1])
        return next(lines)
    monkeypatch.setattr("builtins.input", fake_input)
    assert main(["play", "--reasons", "0"]) == 0
    assert prompts[:3] == ["p3 (UTG) to act, stack 100, 1 to call > ", "p4 (HJ) to act, stack 100, 3 to call > ",
                           "p5 (CO) to act, stack 100, 3 to call > "]
    assert prompts[5] == "p2 (BB) to act, stack 99, 2 to call > " and prompts[6] == "deal the flop > "
    assert prompts[7] == "p1 (SB) to act, stack 97, check > " and prompts[8] == "p2 (BB) to act, stack 97, check > "
    assert "p3 cbr 3, p4 f, p5 f, p6 f, p1 cc, p2 cc, d db Ks8h4d, p1 cc" in capsys.readouterr().out
    prompts.clear()
    lines = iter(["p3 cbr 100", "p1 f", "p2 cc", "f", "quit"])
    assert main(["play", "--players", "3", "--reasons", "0"]) == 0
    assert prompts[3] == "hand over > " and "error: nobody is to act" in capsys.readouterr().out


@pytest.mark.skipif(not have_models, reason="trained models not present")
def test_play_auto(monkeypatch, capsys):
    """'auto pN' plays everyone else until pN is to act; 'auto' alone stops at the end of the street or hand."""
    from poker_player.cli import main
    lines = iter(["cards p6 AhAd", "argmax", "auto p6", "show", "auto", "auto p9", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["play", "--reasons", "0"]) == 0
    out = capsys.readouterr().out
    assert "(stopped: p6 to act)" in out
    assert out.count("[drawn: no cards]") >= 3                                       # argmax only with cards
    assert "p6 (BTN) raises to" not in out.split("[drawn")[0]
    assert any(r.startswith("  p6 (BTN) raises to") and r.endswith("[cards]") for r in out.splitlines())
    assert "hand over" in out or "street complete" in out
    assert "usage: auto [pN ...]" in out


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
