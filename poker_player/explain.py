"""Why the model acts as it does in a spot (task 7.5): what-if comparisons through the model that makes the decision.

Each what-if changes one thing about the spot (the acting player's cards, their type, the opponents' type, stack
depth, the size of the bet faced, the stakes) and asks the same Predictor again. The change in the action
probabilities is the effect of that input, on the real model (the card model with hero cards, the neural main model
without), not on a stand-in. Things that cannot be changed legally (a bet so big the new stacks can't cover it, a
smaller bet below the minimum) are left out.

Player types are illustrative stat profiles (hands_seen 500, so the model trusts them): they show how the model
reacts to a player's tendencies, not real clusters of players.
"""

from __future__ import annotations

from poker_player.features import STAKES

TYPES = {
    "tight-aggressive": dict(vpip=0.20, pfr=0.16, threebet=0.07, limp=0.02, fold_to_3bet=0.55, cbet=0.70, af=3.0),
    "loose-aggressive": dict(vpip=0.38, pfr=0.28, threebet=0.12, limp=0.04, fold_to_3bet=0.40, cbet=0.75, af=3.5),
    "loose-passive": dict(vpip=0.45, pfr=0.08, threebet=0.03, limp=0.30, fold_to_3bet=0.40, cbet=0.50, af=1.2),
    "tight-passive": dict(vpip=0.13, pfr=0.08, threebet=0.03, limp=0.04, fold_to_3bet=0.70, cbet=0.55, af=1.5),
}
HANDS_SEEN = 500.0


def _probs(d) -> tuple[float, float, float]:
    p = d.action_probs
    return (p.get("fold", 0.0), p.get("check", 0.0) + p.get("call", 0.0), p.get("bet", 0.0) + p.get("raise", 0.0))


def _top_size(d) -> str | None:
    if not d.sizes:
        return None
    z = max(d.sizes, key=lambda z: z["prob"])
    return z["bucket"] + ("" if z["raise_to"] is None else f" (to {z['raise_to']:g})")


def _with_players(state, change):
    """Copy of state with change(i, player_dict) -> player_dict applied to every player."""
    d = state.model_dump()
    d["players"] = [change(i, p) for i, p in enumerate(d["players"])]
    return type(state)(**d)


def _type_stats(name: str) -> dict:
    return {**TYPES[name], "hands_seen": HANDS_SEEN}


def _last_bet(state, actor: int):
    """Index of the action that set the bet the actor faces (last 'cbr' this street by someone else), else None."""
    for j in range(len(state.actions) - 1, -1, -1):
        p = state.actions[j].split()
        if p[0] == "d":
            return None
        if p[1] == "cbr" and int(p[0][1:]) - 1 != actor:
            return j
    return None


def variants(P, state, vs_hands=()) -> list[tuple[str, str, object]]:
    """(group, label, GameState) what-ifs for the spot; illegal ones are dropped later."""
    actor = P._replay(state)[2]
    out = []
    if state.hero_cards:
        out.append(("cards", "without your cards (the model's range for this player)",
                    state.model_copy(update={"hero_cards": None})))
    for h in vs_hands:
        if h and h != state.hero_cards:
            out.append(("cards", f"with {h}", state.model_copy(update={"hero_cards": h})))
    hero_stats = state.players[actor].stats
    if hero_stats is not None:
        out.append(("you", "you: a new player (no history)",
                    _with_players(state, lambda i, p: {**p, "stats": None} if i == actor else p)))
    for name in TYPES:
        out.append(("you", f"you: {name}",
                    _with_players(state, lambda i, p, n=name: {**p, "stats": _type_stats(n)} if i == actor else p)))
    if any(p.stats is not None for i, p in enumerate(state.players) if i != actor):
        out.append(("opponents", "opponents: unknown players",
                    _with_players(state, lambda i, p: p if i == actor else {**p, "stats": None})))
    for name in ("tight-aggressive", "loose-passive"):
        out.append(("opponents", f"opponents: all {name}",
                    _with_players(state, lambda i, p, n=name: p if i == actor else {**p, "stats": _type_stats(n)})))
    if all(p.stack is not None for p in state.players):
        for bb in (30, 200):
            out.append(("stacks", f"everyone {bb} bb deep",
                        _with_players(state, lambda i, p, b=bb: {**p, "stack": b * state.big_blind})))
    j = _last_bet(state, actor)
    if j is not None:
        p = state.actions[j].split()
        for f, word in ((0.5, "half"), (2.0, "double")):
            acts = list(state.actions)
            acts[j] = f"{p[0]} cbr {round(float(p[2]) * f, 2):g}"
            out.append(("bet faced", f"facing {word} the bet ({p[0]} to {round(float(p[2]) * f, 2):g})",
                        state.model_copy(update={"actions": acts})))
    k = STAKES.index(state.stakes)
    for other in {STAKES[0], STAKES[4]} - {state.stakes}:
        out.append(("stakes", f"at {other.replace('NLH', 'NL')}" + (" (lower)" if STAKES.index(other) < k else
                                                                     " (higher)"),
                    state.model_copy(update={"stakes": other})))
    return out


def explain(P, state, vs_hands=()) -> dict:
    """Base decision and every legal what-if: probabilities (fold, check/call, bet/raise), top size bucket, and the
    change vs the base. Uses argmax mode (probabilities do not depend on the mode)."""
    base = P.predict(state, mode="argmax", n_reasons=0)
    rows = []
    for group, label, s in variants(P, state, vs_hands):
        try:
            d = P.predict(s, mode="argmax", n_reasons=0)
        except ValueError:
            continue
        rows.append({"group": group, "label": label, "probs": _probs(d), "size": _top_size(d)})
    b = _probs(base)
    for r in rows:
        r["delta"] = tuple(x - y for x, y in zip(r["probs"], b))
        r["shift"] = 0.5 * sum(abs(x) for x in r["delta"])          # total variation: share of decisions that change
    return {"base": {"probs": b, "size": _top_size(base), "facing": base.to_call > 0, "used_cards": base.used_cards},
            "rows": rows}


def format_explain(e: dict) -> str:
    names = ("fold", "call" if e["base"]["facing"] else "check", "raise" if e["base"]["facing"] else "bet")
    w = max([len(r["label"]) for r in e["rows"]] + [12])
    head = f"  {'what if':<{w}}  " + "  ".join(f"{n:>7}" for n in names) + "   moves"
    b = e["base"]["probs"]
    L = ["what changes the decision (same model, one input changed at a time):", head,
         f"  {'as given':<{w}}  " + "  ".join(f"{x:7.1%}" for x in b) + "       -"
         + (f"   size: {e['base']['size']}" if e["base"]["size"] else "")]
    group = None
    for r in sorted(e["rows"], key=lambda r: (["cards", "you", "opponents", "stacks", "bet faced", "stakes"]
                                               .index(r["group"]), -r["shift"])):
        if r["group"] != group:
            group = r["group"]
            L.append(f"  [{group}]")
        L.append(f"  {r['label']:<{w}}  " + "  ".join(f"{x:+7.1%}" for x in r["delta"]) + f"  {r['shift']:5.1%}"
                 + (f"   size: {r['size']}" if r["size"] and r["size"] != e["base"]["size"] else ""))
    L.append("  (changes in percentage points vs 'as given'; moves = share of decisions that change)")
    return "\n".join(L)
