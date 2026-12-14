"""Saved practice / session hands as data: long-run stats and step-by-step replays (CLI `stats`, the browser review).

Files are the .phhs written by poker_player.practice (players named 'You' / 'Seat N', every hole card dealt) plus the
.review.jsonl next to them (the model's probabilities for each of your decisions).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from poker_player.features import EVENT_COLS, POSITIONS, STAT_DEF, hand_events
from poker_player.replay import position_labels
from poker_player.sim import STAT_ROW_COLS, _fmt, hand_rows
from poker_player.styles import classify

RARE = 0.10            # an action typical players took less often than this is "rare"


def review_path(save: str | Path) -> Path:
    """Where a session's per-decision review is kept, next to its .phhs."""
    return Path(save).with_suffix(".review.jsonl")


def labels(n: int) -> list[str]:
    """Positions in PHH order as the API names them (heads-up: p1 is the big blind)."""
    return ["BB", "BTN/SB"] if n == 2 else position_labels(n)


def _load(path: Path) -> list:
    from pokerkit import HandHistory

    with open(path, "rb") as f:
        return [h for h in HandHistory.load_all(f) if "You" in (h.players or [])]


def _reviews(path: Path) -> list[dict]:
    p = review_path(path)
    return [json.loads(line) for line in open(p)] if p.exists() else []


def _rare(r: dict) -> bool:
    return r["probs"].get(r["action"], 0.0) < RARE


def hands_table(paths: list[str | Path]) -> list[dict]:
    """One row per saved hand of yours, in play order (files by name = by start time)."""
    out = []
    for path in sorted({Path(p) for p in paths}):
        rev = {}
        for r in _reviews(path):
            rev.setdefault(r["hand"], []).append(r)
        for h in _load(path):
            n, me = len(h.players), h.players.index("You")
            bb = float(h.blinds_or_straddles[1])
            acts = [a.split("#")[0].strip() for a in h.actions]
            holes = {int(a.split()[2][1:]) - 1: a.split()[3] for a in acts if a.startswith("d dh")}
            board = "".join(a.split()[-1] for a in acts if a.startswith("d db"))
            mine = rev.get(int(h.hand), [])
            out.append({"file": path.name, "hand": int(h.hand), "players": n, "position": labels(n)[me],
                        "cards": holes.get(me, ""), "board": board, "bb": bb,
                        "net_bb": (float(h.finishing_stacks[me]) - float(h.starting_stacks[me])) / bb,
                        "showdown": any(a.startswith(f"p{me + 1} sm") for a in acts),
                        "decisions": len(mine), "rare": sum(_rare(r) for r in mine)})
    return out


def stats_data(paths: list[str | Path], min_spot: int = 3) -> dict:
    """Long-run numbers over saved files: results (total, per file, cumulative by hand), your stats and closest
    style, results by position, and the spots where you most often took an action typical players rarely take."""
    paths = sorted({Path(p) for p in paths})
    hands = hands_table(paths)
    out = {"files": [], "hands": len(hands), "net_bb": 0.0, "bb100": None, "series": [], "stats": None,
           "style": None, "positions": [], "decisions": 0, "rare_share": None, "leaks": [], "has_review": False}
    if not hands:
        return out
    H = pd.DataFrame(hands)
    out["net_bb"] = float(H["net_bb"].sum())
    out["bb100"] = out["net_bb"] / len(H) * 100
    out["files"] = [{"file": f, "hands": int(len(g)), "net_bb": float(g["net_bb"].sum())}
                    for f, g in H.groupby("file", sort=False)]
    cum = H["net_bb"].cumsum()
    out["series"] = [{"i": k + 1, "file": r["file"], "hand": r["hand"], "net_bb": r["net_bb"], "cum_bb": float(c)}
                     for k, (r, c) in enumerate(zip(hands, cum))]
    rows = []
    for path in paths:
        for k, h in enumerate(_load(path)):
            acts = [a.split("#")[0].strip() for a in h.actions]
            rec = {"players": list(h.players), "holes": [a.split()[3] for a in acts if a.startswith("d dh")],
                   "actions": [a for a in acts if not a.startswith("d dh")],
                   "stacks": [float(v) for v in h.starting_stacks], "sb": float(h.blinds_or_straddles[0]),
                   "bb": float(h.blinds_or_straddles[1]), "hand_id": f"{path.name}#{k}", "table": 0, "hand_no": k}
            rows += hand_rows(rec, "PS", "100NLH")
    D = pd.DataFrame(rows)
    if len(D):
        E = hand_events(D.assign(hand_idx=pd.factorize(D["hand_id"])[0])[STAT_ROW_COLS + ["hand_idx"]])
        if (E["player"] == "You").any():
            c = E[E["player"] == "You"][EVENT_COLS].sum()
            c["hands"] = len(H)                              # every hand was dealt to you (walks have no decision)
            out["stats"] = {s: (float(c[m] / c[o]) if c[o] else None) for s, (m, o, _) in STAT_DEF.items()}
            mean = dict(zip(["vpip", "pfr", "limp", "threebet", "af"],
                            json.loads((Path(__file__).parent / "styles.json").read_text())["scale"]["mean"]))
            mean["af"] = float(np.exp(mean["af"]))         # the scale holds log AF
            out["style"] = classify({s: (v if v is not None else mean.get(s, 0.0)) for s, v in out["stats"].items()})
    order = {p: k for k, p in enumerate(POSITIONS)}
    out["positions"] = [{"position": p, "hands": int(len(g)), "net_bb": float(g["net_bb"].sum()),
                         "bb100": float(g["net_bb"].mean() * 100)}
                        for p, g in sorted(H.groupby("position"), key=lambda kv: order.get(kv[0], 99))]
    reviews = [r for p in paths for r in _reviews(p)]
    if reviews:
        R = pd.DataFrame(reviews)
        R["facing"] = np.where(R["to_call"] > 0, "facing a bet", "not facing a bet")
        R["p"] = [r["probs"].get(r["action"], 0.0) for r in reviews]
        R["rare"] = R["p"] < RARE
        out.update(has_review=True, decisions=int(len(R)), rare_share=float(R["rare"].mean()))
        g = (R.groupby(["street", "facing", "action"], sort=False)
             .agg(n=("p", "size"), rare=("rare", "sum"), typical=("p", "mean")).reset_index())
        g = g[(g["n"] >= min_spot) & (g["rare"] > 0)].sort_values(["rare", "typical"], ascending=[False, True])
        out["leaks"] = [{"street": r.street, "facing": r.facing, "action": r.action, "n": int(r.n),
                         "rare": int(r.rare), "typical": float(r.typical)} for r in g.head(5).itertuples()]
    return out


def stats_text(d: dict) -> list[str]:
    """The terminal version of stats_data."""
    if not d["hands"]:
        return ["  no saved hands found (practice / session save to sessions/ by default)"]
    nh, total = d["hands"], d["net_bb"]
    L = [f"  {len(d['files'])} file(s), {nh} hands: you {total:+.1f} bb ({d['bb100']:+.1f} bb/100)"
         + ("" if nh >= 1000 else f"; with {nh} hands bb/100 is mostly luck (it settles after thousands of hands)")]
    L += [f"    {f['file']}: {f['hands']} hands, {f['net_bb']:+.1f} bb" for f in d["files"]]
    s = d["stats"]
    if s:
        pc = lambda k: f"{s[k]:.0%}" if s[k] is not None else "-"           # noqa: E731
        af = f"{s['af']:.1f}" if s["af"] is not None else "-"
        L.append(f"  your play: VPIP {pc('vpip')}, PFR {pc('pfr')}, 3-bet {pc('threebet')}, limp {pc('limp')}, "
                 f"c-bet {pc('cbet')}, fold to 3-bet {pc('fold_to_3bet')}, AF {af}")
        L.append(f"  closest real style: {d['style']}" + ("" if nh >= 200 else f" (from {nh} hands: a rough read; "
                 "stats with no chance yet count as average)"))
    L.append("  by position:   hands     bb   bb/100")
    L += [f"    {p['position']:10} {p['hands']:7d} {p['net_bb']:+7.1f} {p['bb100']:+8.1f}" for p in d["positions"]]
    if not d["has_review"]:
        L.append("  no review data (files saved before this was added): leaks need new sessions")
        return L
    L.append(f"  your decisions vs typical players: {d['decisions']} decisions, {d['rare_share']:.0%} were rare "
             f"(< {RARE:.0%})")
    if not d["leaks"]:
        L.append("  no spot where you were often rare")
    else:
        L.append("  spots where you most often did what typical players rarely do:")
        L += [f"    {r['street']}, {r['facing']}: you {r['action']} {r['n']} times, {r['rare']} of them rare; typical "
              f"players {r['action']} {r['typical']:.0%} of the time there on average" for r in d["leaks"]]
    return L


YOU_VERBS = {"folds": "fold", "checks": "check", "calls": "call", "bets": "bet", "raises": "raise",
             "shows": "show", "mucks": "muck"}


def says(name: str, phrase: str) -> str:
    """'Seat 3 (BTN) raises to 9' / 'You (BTN) raise to 9': the verb agrees with 'You'."""
    if name.startswith("You"):
        first, _, rest = phrase.partition(" ")
        phrase = f"{YOU_VERBS.get(first, first)} {rest}".rstrip()
    return f"{name} {phrase}"


def describe_action(act: str, i: int, bets: list[float], stacks: list[float]) -> str:
    """A PHH action of player i in words, given the table just before it."""
    owe = min(max(bets) - bets[i], stacks[i])
    kind = act.split()[1]
    if kind == "f":
        return "folds"
    if kind == "cc":
        return "checks" if owe == 0 else f"calls {_fmt(owe)}" + (" (all-in)" if owe == stacks[i] else "")
    x = float(act.split()[2])
    allin = " (all-in)" if abs(x - (bets[i] + stacks[i])) < 0.005 else ""
    return (f"bets {_fmt(x)}" if max(bets) == 0 else f"raises to {_fmt(x)}") + allin


def replay_steps(path: str | Path, hand: int) -> dict:
    """Hand `hand` (its number in the file) as a list of table states: the deal, then one per action, each with
    stacks, bets, folded, who acts next, board, pot and the action in words; your decisions carry the model's
    probabilities from the review file. All hole cards are included (the page decides what to show)."""
    path = Path(path)
    hs = {int(h.hand): h for h in _load(path)}
    if hand not in hs:
        raise KeyError(f"no hand {hand} in {path.name}")
    h = hs[hand]
    n = len(h.players)
    pos = labels(n)
    names = list(h.players)
    acts = [a.split("#")[0].strip() for a in h.actions]
    holes = {int(a.split()[2][1:]) - 1: a.split()[3] for a in acts if a.startswith("d dh")}
    shown: dict[int, str] = {}
    mine = iter([r for r in _reviews(path) if r["hand"] == hand])
    steps, board = [], ""
    states = iter(h)
    st = next(states)                                        # blinds posted, nothing dealt yet

    def snap(text: str, who: int | None, review: dict | None) -> dict:
        return {"text": text, "who": who, "review": review, "board": board,
                "pot": float(st.total_pot_amount), "to_act": st.actor_index,
                "stacks": [float(v) for v in st.stacks], "bets": [float(v) for v in st.bets],
                "folded": [not s for s in st.statuses], "shown": dict(shown)}

    for a in acts:
        p = a.split()
        if p[0] == "d" and p[1] == "dh":
            st = next(states)
            continue
        if not steps:                                        # the table just before the first action
            steps.append(snap("cards dealt", None, None))
        bets, stacks, actor = [float(v) for v in st.bets], [float(v) for v in st.stacks], st.actor_index
        st = next(states)
        if p[0] == "d":
            board += p[-1]
            street = {6: "Flop", 8: "Turn", 10: "River"}.get(len(board), "Board")
            steps.append(snap(f"{street}: {' '.join(board[k:k + 2] for k in range(0, len(board), 2))}", None, None))
            continue
        i = int(p[0][1:]) - 1
        if p[1] == "sm":
            if len(p) > 2:
                shown[i] = p[2]
            steps.append(snap(says(f"{names[i]} ({pos[i]})", "shows " + p[2] if len(p) > 2 else "mucks"), i, None))
            continue
        review = next(mine, None) if names[i] == "You" else None
        text = describe_action(a, actor if actor is not None else i, bets, stacks)
        steps.append(snap(says(f"{names[i]} ({pos[i]})", text), i, review))
    if not steps:
        steps.append(snap("cards dealt", None, None))
    me = names.index("You")
    return {"file": path.name, "hand": hand, "players": names, "positions": pos, "holes": holes, "you": me,
            "bb": float(h.blinds_or_straddles[1]), "sb": float(h.blinds_or_straddles[0]),
            "start": [float(v) for v in h.starting_stacks], "finish": [float(v) for v in h.finishing_stacks],
            "net": [float(f) - float(s) for s, f in zip(h.starting_stacks, h.finishing_stacks)], "steps": steps}
