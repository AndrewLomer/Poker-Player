"""Blind human review of model decisions (task 7.4).

A spot is a real decision from the test split, shown up to the moment the player acted. The reviewer sees two
options, the action the real player took and an action the model sampled for the same spot, in random order, and
says which one they think the human took (or that they can't tell). If the model plays like a human, reviewers
pick the human about 50% of the time.

This module holds the parts that need no data: spot rendering, option text, and scoring. scripts/review_hands.py
builds the spots from the hand histories and runs the review.
"""

from __future__ import annotations

import math
from collections import defaultdict

from poker_player.replay import position_labels

STREET_NAMES = ["Preflop", "Flop", "Turn", "River"]


def _bb(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".") + " bb"


def _seats(spot: dict) -> tuple[list[str], list[float]]:
    """Position labels and blind posts in PHH seat order. Heads-up, PHH applies the blind list reversed: p1 posts the
    big blind and p2 is the button / small blind (poker_player.replay)."""
    n = len(spot["stacks"])
    if n == 2:
        return ["BB", "BTN/SB"], [spot["bb"], spot["sb"]]
    return position_labels(n), [spot["sb"], spot["bb"]] + [0.0] * (n - 2)


def round_bb(v: float, preflop: bool = True) -> float:
    """Display grid for bet / raise amounts in bb, the same for real and model options: preflop 0.5 bb under 10 bb,
    postflop 1 bb; 1 bb under 50 bb, then 5 bb. Real players pick round amounts and the model's sampled sizes are
    not round: postflop under 10 bb, 15% of real amounts vs 45% of the model's fell on a half bb with a 0.5 grid."""
    step = (0.5 if preflop else 1.0) if v < 10 else 1.0 if v < 50 else 5.0
    return max(step, round(v / step) * step)


def _walk(spot: dict):
    """Replay the spot's actions with plain chip arithmetic (the actions were checked by pokerkit when the spot was
    built). Returns the state at the end: stacks behind, street bets, pot before this street, board, and events
    (street, seat, code, value, all-in) in order."""
    n = len(spot["stacks"])
    st = {"street": 0, "stack": [float(s) - spot["ante"] for s in spot["stacks"]], "bet": [0.0] * n,
          "pot": spot["ante"] * n, "folded": [False] * n, "board": "", "events": []}
    for i, b in enumerate(_seats(spot)[1]):
        b = min(b, st["stack"][i])
        st["bet"][i] += b
        st["stack"][i] -= b
    for a in spot["actions"]:
        p = a.split()
        if p[0] == "d":
            if p[1] == "db":
                st["pot"] += sum(st["bet"])
                st["bet"] = [0.0] * n
                st["street"] += 1
                st["board"] += p[2]
                st["events"].append((st["street"], None, "board", p[2], False))
            continue
        i = int(p[0][1:]) - 1
        if p[1] == "f":
            st["folded"][i] = True
            st["events"].append((st["street"], i, "f", None, False))
        elif p[1] == "cc":
            put = min(max(st["bet"]) - st["bet"][i], st["stack"][i])
            st["bet"][i] += put
            st["stack"][i] -= put
            st["events"].append((st["street"], i, "cc", put, st["stack"][i] <= 1e-9 and put > 0))
        else:
            to = float(p[2])
            put = to - st["bet"][i]
            raise_ = st["street"] == 0 or max(st["bet"]) > 1e-9
            st["bet"][i] = to
            st["stack"][i] -= put
            st["events"].append((st["street"], i, "cbr", (to, raise_), st["stack"][i] <= 1e-9))
    return st


def describe(spot: dict, code: str, amount: float | None, st: dict | None = None) -> str:
    """One option in words, identical formatting for real and model actions. code: f / cc / cbr; amount: raise-to
    chips for cbr (ignored otherwise)."""
    st = st or _walk(spot)
    i, bb = spot["seat"], spot["bb"]
    to_call = max(st["bet"]) - st["bet"][i]
    if code == "f":
        return "fold"
    if code == "cc":
        if to_call <= 1e-9:
            return "check"
        put = min(to_call, st["stack"][i])
        return f"call {_bb(put / bb)}" + (" (all-in)" if put >= st["stack"][i] - 1e-9 else "")
    to = float(amount)
    allin = to - st["bet"][i] >= st["stack"][i] - 1e-9
    pot = st["pot"] + sum(st["bet"])
    if allin:
        to = st["bet"][i] + st["stack"][i]
        shown = to / bb
    else:
        shown = round_bb(to / bb, st["street"] == 0)
    if st["street"] > 0 and max(st["bet"]) <= 1e-9:
        txt = f"bet {_bb(shown)} ({shown * bb / pot:.0%} pot)"
    else:
        txt = f"raise to {_bb(shown)}"
    return txt + (" (all-in)" if allin else "")


def render(spot: dict) -> str:
    """The spot in words: table, stacks, action so far by street, board, and what the player faces."""
    n, bb, i = len(spot["stacks"]), spot["bb"], spot["seat"]
    pos = _seats(spot)[0]
    st = _walk(spot)
    head = f"{spot['site']} {spot['stakes'].replace('NLH', 'NL')}, {n} players"
    stacks = ", ".join(f"{pos[k]} {_bb(spot['stacks'][k] / bb)}" for k in range(n))
    L = [head, f"Starting stacks: {stacks}",
         f"Player to act: {pos[i]}, cards " + (" ".join(spot["cards"][j:j + 2] for j in (0, 2)) if spot.get("cards")
                                              else "not shown")]
    lines: dict[int, list[str]] = defaultdict(list)
    for street, k, code, v, allin in st["events"]:
        if code == "board":
            continue
        if code == "f":
            w = f"{pos[k]} folds"
        elif code == "cc":
            w = f"{pos[k]} checks" if not v else f"{pos[k]} calls {_bb(v / bb)}"
        else:
            to, raise_ = v
            w = f"{pos[k]} {'raises to' if raise_ else 'bets'} {_bb(to / bb)}"
        lines[street].append(w + (" (all-in)" if allin else ""))
    board = spot.get("board") or st["board"]
    for s in range(st["street"] + 1):
        title = STREET_NAMES[s]
        if s > 0:
            cards = board[[0, 6, 8][s - 1]:[6, 8, 10][s - 1]]
            title += f" [{' '.join(cards[j:j + 2] for j in range(0, len(cards), 2))}]"
        acts = lines.get(s, [])
        L.append(f"{title}: " + (", ".join(acts) if acts else "-"))
    to_call = max(st["bet"]) - st["bet"][i]
    pot = st["pot"] + sum(st["bet"])
    L.append(f"Pot {_bb(pot / bb)}, {pos[i]} to act with {_bb(st['stack'][i] / bb)} behind, "
             + (f"{_bb(min(to_call, st['stack'][i]) / bb)} to call" if to_call > 1e-9 else "nothing to call"))
    return "\n".join(L)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def score(key: dict, answers: dict) -> dict:
    """key: spot id -> {"human": "a"|"b", plus slice fields}; answers: spot id -> "a"|"b"|"t" (can't tell).
    Returns counts and the human-identification rate (correct / decided) overall and by slice."""
    def agg(ids):
        right = sum(answers[s] == key[s]["human"] for s in ids)
        unsure = sum(answers[s] == "t" for s in ids)
        dec = len(ids) - unsure
        lo, hi = wilson(right, dec)
        return {"answered": len(ids), "cant_tell": unsure, "decided": dec, "picked_human": right,
                "rate": right / dec if dec else math.nan, "ci_low": lo, "ci_high": hi}

    ids = [s for s in answers if s in key]
    out = {"all": agg(ids)}
    for field in ("street", "site", "cards_known", "model_action"):
        groups: dict = defaultdict(list)
        for s in ids:
            groups[str(key[s].get(field))].append(s)
        out[field] = {g: agg(v) for g, v in sorted(groups.items())}
    return out
