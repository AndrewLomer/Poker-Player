"""Replay a No-Limit Hold'em hand from PHH fields and emit one row per decision.

Pure Python, no pokerkit dependency, so it is fast and easy to unit test.
A "decision" is any fold / check / call / bet / raise by a player.

PHH conventions used here:
  * players are ordered from the small blind: p1 = SB, p2 = BB, ..., last = button
    (heads-up: p1 = SB/button, p2 = BB)
  * "pN cbr X" means bet/raise TO X (total chips put in on this street)
  * "d dh pN AcKd" deals hole cards ("????" = hidden), "d db ..." deals board cards
  * "pN sm AcKd" shows cards at showdown
"""

from __future__ import annotations

import math
import re

STREETS = ["preflop", "flop", "turn", "river"]
CARD_RE = re.compile(r"[2-9TJQKA][cdhs]")


def position_labels(n: int) -> list[str]:
    """Seat labels for n players, in PHH order (SB first, button last)."""
    if n == 2:
        return ["BTN/SB", "BB"]
    from_button = {0: "BTN", 1: "CO", 2: "HJ", 3: "LJ"}
    labels = []
    for i in range(n):
        if i == 0:
            labels.append("SB")
        elif i == 1:
            labels.append("BB")
        elif (n - 1 - i) in from_button and not (i == 2 and n - 1 - i == 3):
            labels.append(from_button[n - 1 - i])
        elif i == 2:
            labels.append("UTG")
        else:
            labels.append(f"UTG+{i - 2}")
    return labels


def _cards(text: str) -> str | None:
    found = CARD_RE.findall(text or "")
    return "".join(found) if found else None


def _as_list(value, n: int) -> list[float]:
    if value is None:
        return [0.0] * n
    if isinstance(value, (int, float)):
        return [float(value)] * n
    values = [float(v) for v in value]
    return values + [0.0] * (n - len(values))


def _clean(x: float) -> float:
    """inf (unknown stack on some iPoker hands) becomes NaN in the output."""
    return float("nan") if math.isinf(x) else x


def known_hole_cards(actions: list[str], n: int) -> list[str | None]:
    """Hole cards per player from deals or showdown. The player always knew
    their own cards, so using showdown cards for their earlier decisions is
    not leakage."""
    cards: list[str | None] = [None] * n
    for raw in actions:
        parts = raw.split("#")[0].split()
        if len(parts) >= 4 and parts[0] == "d" and parts[1] == "dh":
            i = int(parts[2][1:]) - 1
            cards[i] = _cards(parts[3]) or cards[i]
        elif len(parts) >= 3 and parts[1] == "sm" and parts[0].startswith("p"):
            i = int(parts[0][1:]) - 1
            cards[i] = _cards(parts[2]) or cards[i]
    return cards


def replay_hand(
    actions: list[str],
    starting_stacks,
    blinds_or_straddles,
    antes=None,
    players: list[str] | None = None,
    hand_id: str = "",
) -> list[dict]:
    """Return one dict per player decision, describing the state BEFORE it."""
    n = len(starting_stacks)
    stacks = [float(s) for s in starting_stacks]
    # A negative blind is a live post by a player joining or returning to the table (HandHQ; pokerkit posts -x as a
    # bet of x). A dead small blind posted with it is in antes. ~3% of hands have one.
    blinds = [abs(b) for b in _as_list(blinds_or_straddles, n)]
    antes = _as_list(antes, n)
    players = list(players) if players else [f"p{i + 1}" for i in range(n)]
    labels = position_labels(n)
    if n == 2:
        # PHH/pokerkit heads-up: the blind and ante lists are applied reversed
        # (pokerkit state.py does blinds_or_straddles[::-1] for 2 players), so
        # [0.5, 1] means p1 posts the BB and p2 is the button/SB, acting first.
        blinds = blinds[::-1]
        antes = antes[::-1]
        big = 0 if blinds[0] > blinds[1] else 1
        labels = ["BB" if i == big else "BTN/SB" for i in range(2)]
    hole = known_hole_cards(actions, n)

    bb = max(blinds)
    if bb <= 0:
        raise ValueError("no big blind found")

    pot = 0.0
    for i in range(n):  # antes are dead money
        a = min(antes[i], stacks[i])
        stacks[i] -= a
        pot += a
    contrib = [0.0] * n  # chips put in on the current street
    for i in range(n):
        b = min(blinds[i], stacks[i])
        stacks[i] -= b
        contrib[i] = b
        pot += b

    active = [True] * n
    street = 0
    board = ""
    bet_level = max(contrib)
    raises_this_street = 0
    preflop_aggressor: int | None = None
    history: list[str] = []
    rows: list[dict] = []

    for raw in actions:
        text = raw.split("#")[0].strip()
        if not text:
            continue
        parts = text.split()

        if parts[0] == "d":
            if parts[1] == "db":
                street = min(street + 1, 3)
                board += _cards(parts[2]) or ""
                contrib = [0.0] * n
                bet_level = 0.0
                raises_this_street = 0
                history.append("/")
            continue

        i = int(parts[0][1:]) - 1
        verb = parts[1]
        if verb not in ("f", "cc", "cbr"):
            continue  # showdown, muck, etc.

        to_call = max(bet_level - contrib[i], 0.0)
        others = [stacks[j] for j in range(n) if j != i and active[j]]
        eff = min(stacks[i], max(others)) if others else stacks[i]

        row = {
            "hand_id": hand_id,
            "player": players[i],
            "seat": i + 1,
            "num_players": n,
            "position": labels[i],
            "street": STREETS[street],
            "hole_cards": hole[i],
            "board": board or None,
            "stack_bb": _clean(stacks[i] / bb),
            "eff_stack_bb": _clean(eff / bb),
            "pot_bb": pot / bb,
            "to_call_bb": to_call / bb,
            "pot_odds": to_call / (pot + to_call) if to_call > 0 else 0.0,
            "spr": _clean(eff / pot) if pot > 0 else float("nan"),
            "num_active": sum(active),
            "raises_this_street": raises_this_street,
            "is_preflop_aggressor": preflop_aggressor == i if street > 0 else False,
            "history": " ".join(history),
            "big_blind": bb,
        }

        if verb == "f":
            action, put_in, raise_to = "fold", 0.0, 0.0
            active[i] = False
        elif verb == "cc":
            put_in = min(to_call, stacks[i])
            action = "call" if to_call > 0 else "check"
            raise_to = contrib[i] + put_in
        else:  # cbr
            raise_to = float(parts[2])
            put_in = raise_to - contrib[i]
            action = "bet" if bet_level == 0 else "raise"
            bet_level = raise_to
            raises_this_street += 1
            if street == 0:
                preflop_aggressor = i

        stacks[i] -= put_in
        contrib[i] += put_in
        pot_before = row["pot_bb"] * bb
        pot += put_in

        row.update(
            {
                "action": action,
                "amount_to_bb": raise_to / bb,
                "put_in_bb": put_in / bb,
                "size_pct_pot": put_in / pot_before if action in ("bet", "raise") and pot_before > 0 else float("nan"),
                "is_allin": action != "fold" and not math.isinf(stacks[i]) and stacks[i] <= 1e-9,
            }
        )
        rows.append(row)
        code = {"fold": "F", "check": "X", "call": "C", "bet": "B", "raise": "R"}[action]
        history.append(f"{labels[i]}:{code}{'' if action in ('fold', 'check', 'call') else round(raise_to / bb, 2)}")

    return rows
