import math

from poker_player.replay import position_labels, replay_hand


def test_position_labels():
    assert position_labels(2) == ["BTN/SB", "BB"]
    assert position_labels(6) == ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
    assert position_labels(9) == ["SB", "BB", "UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO", "BTN"]


def test_open_and_everyone_folds():
    # The first hand from the ABS 1000NL file: p3 opens to 47.50, all fold.
    rows = replay_hand(
        actions=[f"d dh p{i} ????" for i in range(1, 6)] + ["p3 cbr 47.50", "p4 f", "p5 f", "p1 f", "p2 f"],
        starting_stacks=[1000, 1000, 1000, 1000, 1000],
        blinds_or_straddles=[5, 10, 0, 0, 0],
    )
    assert [r["action"] for r in rows] == ["raise", "fold", "fold", "fold", "fold"]
    opener = rows[0]
    assert opener["position"] == "HJ"
    assert opener["pot_bb"] == 1.5 and opener["to_call_bb"] == 1.0
    assert opener["amount_to_bb"] == 4.75
    assert rows[3]["position"] == "SB" and rows[3]["to_call_bb"] == 4.25
    assert rows[0]["hole_cards"] is None


def test_postflop_and_showdown_cards():
    rows = replay_hand(
        actions=[
            "d dh p1 ????", "d dh p2 ????", "d dh p3 ????",
            "p3 cbr 3", "p1 f", "p2 cc",
            "d db Ah7c2d",
            "p2 cc", "p3 cbr 4", "p2 cbr 12", "p3 cc",
            "d db Ks",
            "p2 cbr 85", "p3 cc",
            "p2 sm AsAd", "p3 sm AcKc",
        ],
        starting_stacks=[100, 100, 100],
        blinds_or_straddles=[0.5, 1, 0],
    )
    actions = [(r["street"], r["position"], r["action"]) for r in rows]
    assert actions[2] == ("preflop", "BB", "call")
    assert actions[3] == ("flop", "BB", "check")
    assert actions[4] == ("flop", "BTN", "bet")
    assert actions[5] == ("flop", "BB", "raise")

    flop_bet = rows[4]
    assert flop_bet["pot_bb"] == 6.5          # 3 + 3 + 0.5 dead SB
    assert flop_bet["is_preflop_aggressor"] is True
    assert math.isclose(flop_bet["size_pct_pot"], 4 / 6.5)
    assert flop_bet["board"] == "Ah7c2d"
    assert flop_bet["hole_cards"] == "AcKc"   # filled in from showdown

    shove = rows[7]
    assert shove["street"] == "turn" and shove["is_allin"] is True
    assert shove["stack_bb"] == 85 and shove["eff_stack_bb"] == 85
    assert rows[8]["action"] == "call" and rows[8]["is_allin"] is True


def test_heads_up_reversed_blinds():
    # Real PHH files list heads-up blinds small-first ([5, 10]); pokerkit applies
    # them reversed, so p1 posts the big blind and p2 is button/SB, acting first.
    rows = replay_hand(
        actions=["d dh p1 ????", "d dh p2 ????", "p2 cbr 25", "p1 cc"],
        starting_stacks=[1000, 500],
        blinds_or_straddles=[5, 10],
    )
    assert rows[0]["position"] == "BTN/SB" and rows[0]["seat"] == 2
    assert rows[0]["big_blind"] == 10
    assert rows[0]["stack_bb"] == 49.5 and rows[0]["to_call_bb"] == 0.5
    assert rows[1]["position"] == "BB" and rows[1]["to_call_bb"] == 1.5


def test_unknown_stack_becomes_nan():
    rows = replay_hand(
        actions=["p1 cc", "p2 cc"],
        starting_stacks=[float("inf"), 100],
        blinds_or_straddles=[1, 2],
    )
    assert math.isnan(rows[0]["stack_bb"])
    assert rows[0]["is_allin"] is False


def test_heads_up_real_hand_matches_pokerkit():
    # PS 100NL hand: blinds [0.50, 1.00]; p2 (button) raises to 2, p1 3-bets to 8, p2 folds.
    # pokerkit's final stacks are p1 232.15, p2 99.50, i.e. p2 put in 2 and p1 is the BB.
    rows = replay_hand(
        actions=["d dh p1 ????", "d dh p2 ????", "p2 cbr 2", "p1 cbr 8", "p2 f"],
        starting_stacks=[230.15, 101.50],
        blinds_or_straddles=[0.50, 1.00],
        antes=[0, 0],
    )
    assert [(r["position"], r["action"]) for r in rows] == [
        ("BTN/SB", "raise"), ("BB", "raise"), ("BTN/SB", "fold")]
    assert rows[0]["to_call_bb"] == 0.5 and rows[0]["pot_bb"] == 1.5
    assert rows[1]["to_call_bb"] == 1.0 and rows[1]["stack_bb"] == 229.15
    assert rows[2]["to_call_bb"] == 6.0


def test_history_distinguishes_check_and_call():
    rows = replay_hand(
        actions=["p3 cc", "p1 cc", "p2 cc", "d db Ah7c2d", "p1 cc", "p2 cbr 2", "p3 cc"],
        starting_stacks=[100, 100, 100],
        blinds_or_straddles=[0.5, 1, 0],
    )
    assert rows[3]["history"] == "BTN:C SB:C BB:X /"
    assert rows[5]["history"] == "BTN:C SB:C BB:X / SB:X BB:B2.0"


def test_posted_blind_is_live():
    # PS 100NL, ps NLH handhq_111 hand 144 (60044180812): CO (p5) posts 1 bb to join (written -1.00), HJ opens to 4,
    # all fold. Winnings 3.50 = SB 0.5 + BB 1 + CO's post 1 + HJ's 4 called up to 1.
    rows = replay_hand(
        actions=[f"d dh p{i} ????" for i in range(1, 7)] + ["p3 f", "p4 cbr 4", "p5 f", "p6 f", "p1 f", "p2 f"],
        starting_stacks=[20.40, 101.50, 63.85, 103.40, 38.80, 259.05],
        blinds_or_straddles=[0.50, 1.00, 0, 0, -1.00, 0],
    )
    assert rows[0]["pot_bb"] == 2.5                     # UTG sees SB + BB + the post
    co = rows[2]
    assert co["position"] == "CO" and co["pot_bb"] == 6.5
    assert co["to_call_bb"] == 3.0 and co["stack_bb"] == 37.8


def test_dead_small_blind_post_is_not_live():
    # A dead SB (antes) plus a live BB post: the poster checks his option for 0 more chips.
    rows = replay_hand(
        actions=[f"d dh p{i} ????" for i in range(1, 6)] + ["p3 f", "p4 cc", "p5 f", "p1 cc", "p2 cc"],
        starting_stacks=[100] * 5,
        blinds_or_straddles=[0.5, 1, 0, -1, 0],
        antes=[0, 0, 0, 0.5, 0],
    )
    p4 = rows[1]
    assert p4["to_call_bb"] == 0.0 and p4["action"] == "check" and p4["pot_bb"] == 3.0
