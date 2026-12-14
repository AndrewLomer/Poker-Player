import re

import pytest
from test_predict import have_models

pytestmark = pytest.mark.skipif(not have_models, reason="trained models not present")


@pytest.fixture(scope="module")
def P():
    from poker_player.predict import Predictor
    return Predictor()


def run(P, answers, **kw):
    from poker_player.practice import Practice
    out, lines = [], iter(answers)
    pr = Practice(P, inp=lambda _: next(lines), out=out.append, **kw)
    return pr, out


def test_allin_runout_shows_board_street_by_street(P):
    """Seed 4: you shove, the big blind calls: both hands are tabled, then flop / turn / river one line each."""
    pr, out = run(P, ["allin"], n=3, seat=2, styles=[None, None, "maniac"], seed=4)
    assert pr.play_hand()
    txt = "\n".join(out)
    assert "You (BTN) raises to 100 (all-in)" in txt and "calls 99 (all-in)" in txt
    boards = [line.split(": ")[1].split()[:5] for line in out if re.match(r"  (Flop|Turn|River):", line)]
    assert [len(b) for b in boards] == [3, 4, 5] and boards[1][:3] == boards[0] and boards[2][:4] == boards[1]
    assert "(pot" not in "\n".join(line for line in out if "River:" in line)      # hand over: pot already paid
    assert re.search(r"You \(BTN\) shows 6c 3s  \(one pair\)", txt) and "result: " in txt
    assert "preflop  you raise" in txt and "<- rare" in txt                         # 63o shove: rare
    assert abs(sum(pr.t.bank.values()) - 300) < 1e-6 and pr.hands == 1 and pr.net == -100


def test_input_checks_and_commands(P):
    """Illegal or missing sizes and unknown commands are refused with help; hint / show / session work."""
    pr, out = run(P, ["hint", "show", "session", "b 1000", "b", "x7", "quit"], n=6, seat=3, seed=0)
    assert not pr.play_hand()                                   # quit mid-hand: abandoned, not counted
    txt = "\n".join(out)
    assert "[uses hero cards]" in txt and "  You    " in txt and "0 hands" in txt
    assert "legal: 2 to 100" in txt and "give the amount" in txt and "unknown command" in txt
    assert "(hand abandoned)" in txt and pr.hands == 0


def test_session_carries_stacks_and_rebuys(P):
    pr, out = run(P, ["f", "c", "c", "c", "c", "c", "c", "c", "c", "c"] * 3, n=3, seat=1, seed=1, carry=True)
    assert pr.play_hand()
    bank = dict(pr.t.bank)
    assert abs(sum(bank.values()) - 300) < 1e-6
    pr.t.bank[pr.hero] = 0.0                                    # you are broke: next hand rebuys you
    assert pr.play_hand()
    txt = "\n".join(out)
    assert "You bust and rebuy for 100" in txt and pr.t.rebuys[pr.hero] == 1
    others = [n for n in bank if n != pr.hero]
    assert all(abs(pr.t.bank[n] - bank[n]) < 150 for n in others)   # carried over, not reset to 100
    k = len(out)
    pr.summary(final=True)
    fin = "\n".join(out[k:])
    assert "your rebuys 1" in fin and "  opponents: Seat 2 " in fin and "your play (2 hands)" in fin


def test_cli_practice_and_bad_seat(monkeypatch, capsys):
    from poker_player.cli import main
    assert main(["practice", "--players", "3", "--seat", "4"]) == 2
    assert "--seat must be 1..3" in capsys.readouterr().err
    lines = iter(["quit"] * 5)
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["session", "--players", "4", "--seat", "2", "--seed", "0", "--style", "tight-aggressive"]) == 0
    out = capsys.readouterr().out
    assert "session: stacks carry over" in out and "Session over:" in out
    assert "Seat 1 tight-aggressive, Seat 3 tight-aggressive, Seat 4 tight-aggressive" in out


def test_saved_hands_replay_and_load_into_play(P, tmp_path, monkeypatch, capsys):
    """Every hand goes to the .phhs file with all hole cards and replays in pokerkit to its finishing stacks;
    'play --load' steps through it; session stats count every hand dealt and hide random styles until the end."""
    from pokerkit import HandHistory

    from poker_player.cli import main
    save = tmp_path / "s.phhs"
    pr, out = run(P, ["c"] * 60, n=4, seat=2, seed=5, carry=True, save=save)
    for _ in range(3):
        assert pr.play_hand()
    k = len(out)
    pr.summary()
    mid = "\n".join(out[k:])
    assert "your play (3 hands)" in mid and "  Seat 1   ?" in mid           # styles stay hidden mid-session
    k = len(out)
    pr.summary(final=True)
    assert "hands saved to" in out[-1] and "Seat 1   " + pr.styles[0] in "\n".join(out[k:])
    with open(save, "rb") as f:
        hands = list(HandHistory.load_all(f))
    assert len(hands) == 3 and "You" in hands[0].players
    for h in hands:
        assert sum(a.startswith("d dh") and "?" not in a for a in h.actions) == 4
        st = list(h)[-1]
        assert [float(v) for v in st.stacks] == [float(v) for v in h.finishing_stacks]
    lines = iter(["next", "next", "goto 0", "end", "next", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["play", "--load", str(save), "--hand", "2", "--reasons", "0"]) == 0
    o = capsys.readouterr().out
    n_act = len([a for a in hands[1].actions if not a.startswith("d dh") and " sm" not in a])
    assert f"({n_act} actions; every player's cards set)" in o and "[end of hand]" in o
    assert main(["play", "--load", str(save), "--hand", "9"]) == 2


def test_stats_over_saved_sessions(P, tmp_path, capsys):
    """`cli stats` over saved files: results, your stats, by position, and spots where you were often rare."""
    from poker_player.cli import main
    from poker_player.practice import Practice, review_path
    for seed in (1, 2):
        ans = iter(["c"] * 200)
        pr = Practice(P, 6, 3, seed=seed, inp=lambda _, a=ans: next(a), out=lambda _: None, save=tmp_path / f"{seed}.phhs")
        for _ in range(8):
            assert pr.play_hand()
        assert review_path(tmp_path / f"{seed}.phhs").exists()
    assert main(["stats", str(tmp_path / "1.phhs"), str(tmp_path / "2.phhs"), "--min-spot", "1"]) == 0
    out = capsys.readouterr().out
    assert "2 file(s), 16 hands" in out and "mostly luck" in out and "PFR 0%" in out     # you only ever called
    assert "closest real style: " in out and out.index("    SB ") < out.index("    BB ") < out.index("    BTN ")
    assert "decisions vs typical players" in out
    assert main(["stats", str(tmp_path / "missing.phhs")]) == 2


def test_stack_options(monkeypatch, capsys):
    """--stack with a list is read as --stacks; deep stacks get a note; practice refuses a list."""
    from poker_player.cli import main
    lines = iter(["show", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert main(["play", "--players", "4", "--stack", "1000,960,977,1000"]) == 0
    cap = capsys.readouterr()
    assert "stack      959  in 1" in cap.out and "real stacks in the data are mostly 20-250 bb" in cap.err
    lines = iter(["quit"])
    assert main(["play", "--players", "4", "--stack", "1000,960,977,1000", "--bb", "10"]) == 0
    assert "note:" not in capsys.readouterr().err                                     # 100 bb deep: no note
    with pytest.raises(SystemExit):
        main(["practice", "--stack", "100,200"])
    assert "one starting stack for everyone" in capsys.readouterr().err
