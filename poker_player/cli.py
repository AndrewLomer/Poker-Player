"""Command line for the inference API (task 8.3): enter a spot, see what a 2009 online player would do.

One shot (actions in PHH form, comma separated; see poker_player/predict.py):
    python -m poker_player.cli predict --players 6 --stack 100 --stakes 100NLH \\
        --actions "p3 f, p4 f, p5 cbr 3" --hero AhAd
    python -m poker_player.cli predict --state spot.json --json        # a GameState as JSON
    python -m poker_player.cli predict ... --samples 200                 # sample 200 decisions, show frequencies

Interactive (build a hand action by action; the model's view is shown after each step):
    python -m poker_player.cli play --players 6 --stack 100 --stakes 100NLH
    > ?                 predict for the player to act        > p3 cbr 3   add an action
    > hero AhKd         cards of the player to act           > d db Ks8h4d  deal the flop
    > cards p5 Js9s     player 5's cards for the whole hand (used whenever p5 is to act)
    > a                 let the model act (sampled)           > undo / reset / show / help / quit
    > auto p5           the model plays everyone else until p5 is to act (or the street / hand ends)
    The prompt names the player to act, e.g. "[3 actions] p6 (BTN) to act, stack 100, 3 to call >"; "f" alone = they fold.

Practice (you play one seat, the model plays the rest with their own hidden cards; the board is dealt for you):
    python -m poker_player.cli practice --players 6 --seat 4      # stacks reset every hand
    python -m poker_player.cli session --players 6 --seat 4       # stacks carry over, busted players rebuy
    python -m poker_player.cli stats                               # long-run results and leaks over sessions/
    python -m poker_player.cli practice --web                      # the same in a browser (local page)
    python -m poker_player.cli stats --web                         # charts, stats and hand replays in a browser

Reminder: players are in PHH order (small blind first, button last); heads-up p1 is the BIG blind. Amounts are
chips; "cbr X" means bet/raise TO X on this street. For study and analysis, not live play.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from poker_player.explain import explain, format_explain
from poker_player.features import SITES, STAKES
from poker_player.predict import GameState, Predictor
from poker_player.replay import position_labels
from poker_player.styles import names as style_names
from poker_player.styles import style_stats

BAR = 30



def _stack(v: str) -> float | None:
    try:
        return None if v.strip() == "?" else float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a stack: {v!r} (a number, or '?' on iPoker)") from None


def _stack_arg(v: str):
    """--stack: one stack for everyone; a comma list is taken as --stacks (a common slip)."""
    return [_stack(x) for x in v.split(",")] if "," in v else _stack(v)


def _one_stack_bb(v: str) -> float:
    if "," in v:
        raise argparse.ArgumentTypeError("practice / session use one starting stack for everyone (in bb), e.g. 100")
    try:
        return float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {v!r}") from None


DATA_MAX_BB = 250       # real starting stacks: PS 100NL 6-max p5 / p50 / p95 = 20 / 101 / 220 bb


def _depth_note(stacks_bb: list[float]) -> str | None:
    """A warning when stacks are deeper than nearly all of the 2009 data (the model extrapolates there)."""
    deep = [v for v in stacks_bb if v is not None and v > DATA_MAX_BB]
    if not deep:
        return None
    return (f"note: stacks up to {max(deep):g} bb; real stacks in the data are mostly 20-250 bb (95% under ~220 bb), "
            "so predictions this deep are extrapolations. Stacks are in chips with --bb as the unit "
            "(e.g. --bb 10 makes 1000 chips 100 bb).")


def _bar(p: float) -> str:
    return "#" * int(round(p * BAR))


def format_decision(d, show_reasons: bool = True) -> str:
    L = [f"p{d.player} ({d.position}) {d.street}, to call {d.to_call:g}"
         + ("  [uses hero cards]" if d.used_cards else "")]
    L.append(f"  -> {d.action}" + (f" {d.amount:g}" if d.amount is not None else "")
             + (f"  ({d.size_bucket})" if d.size_bucket else ""))
    L.append("  action:")
    for k, v in d.action_probs.items():
        L.append(f"    {k:<6} {v:6.1%} {_bar(v)}")
    if d.sizes:
        hi = d.legal["max_raise_to"]
        L.append(f"  size if {'raising' if d.to_call > 0 else 'betting'} (legal {d.legal['min_raise_to']:g}"
                 f"-{'stack (unknown)' if hi is None else f'{hi:g}'}):")
        for z in sorted(d.sizes, key=lambda z: float("inf") if z["raise_to"] is None else z["raise_to"]):
            to = "stack" if z["raise_to"] is None else f"{z['raise_to']:g}"
            L.append(f"    {z['bucket']:<20} to {to:<8} {z['prob']:6.1%} {_bar(z['prob'])}")
    if show_reasons and d.reasons:
        L.append("  why (main model, log-odds toward the chosen action):")
        for r in d.reasons:
            L.append(f"    {r['contribution']:+.3f}  {r['feature']} = {r['value']}")
    L.append(f"  models: action {d.models['action']}; size {d.models['size']}")
    return "\n".join(L)


def _seat_styles(a, n: int) -> list[str | None]:
    """Style per seat from --style (everyone) / --styles (p1 first, '?' = unknown player)."""
    if a.styles:
        st = [None if x.strip() in ("?", "-", "") else x.strip() for x in a.styles.split(",")]
        if len(st) != n:
            raise ValueError(f"--styles has {len(st)} entries for {n} players")
    else:
        st = [a.style] * n
    for x in st:
        if x is not None and x not in style_names():
            raise ValueError(f"unknown style {x!r}; choose from {', '.join(style_names())}")
    return st


def _default_sb(a) -> float:
    """Small blind in --bb units with the stakes' real ratio (bb/2; 25NL 0.4 bb: $0.10/$0.25)."""
    from poker_player.sim import stakes_big_blind, stakes_small_blind
    return a.bb * stakes_small_blind(a.stakes) / stakes_big_blind(a.stakes)


def _base(a) -> dict:
    players = [{"stack": s} for s in a.stacks] if a.stacks else [{"stack": a.stack}] * a.players
    players = [dict(p, stats=style_stats(x, a.site, a.stakes), style=x) if x else dict(p)
               for p, x in zip(players, _seat_styles(a, len(players)))]
    return dict(site=a.site, stakes=a.stakes, big_blind=a.bb, small_blind=a.sb if a.sb is not None else _default_sb(a),
                ante=a.ante, players=players)


def _state(a) -> GameState:
    if a.state:
        return GameState(**json.loads(open(a.state).read()))
    acts = [x.strip() for x in (a.actions or "").split(",") if x.strip()]
    return GameState(**_base(a), actions=acts, hero_cards=a.hero)


def cmd_predict(a, P: Predictor) -> int:
    s = _state(a)
    if a.samples:
        ds = [P.predict(s, mode="sample", seed=a.seed + i, n_reasons=0) for i in range(a.samples)]
        c = Counter((d.action, d.amount) for d in ds)
        if a.json:
            print(json.dumps([{"action": k[0], "amount": k[1], "count": n} for k, n in c.most_common()], indent=2))
        else:
            print(f"{a.samples} sampled decisions:")
            for (act, amt), n in c.most_common():
                print(f"  {act:<6} {'' if amt is None else f'{amt:g}':<8} {n / a.samples:6.1%} {_bar(n / a.samples)}")
        return 0
    d = P.predict(s, mode=a.mode, seed=a.seed, n_reasons=a.reasons)
    if a.explain:
        e = explain(P, s, vs_hands=_hands(a.vs_hands))
        if a.json:
            print(json.dumps({"decision": d.model_dump(), "explain": e}, indent=2))
        else:
            print(format_decision(d, a.reasons > 0) + "\n\n" + format_explain(e))
        return 0
    print(d.model_dump_json(indent=2) if a.json else format_decision(d, a.reasons > 0))
    return 0


def _hands(text) -> list[str]:
    return [h.strip() for h in (text or "").replace(" ", ",").split(",") if h.strip()]


HELP = """  ?            predict for the player to act       a          let the model act (sampled) and add it
  pN f|cc|cbr X  add an action ('f', 'cc', 'cbr X' alone = the player to act)   d db Xx..  deal board cards
  auto [pN ..]  the model acts for everyone until the street or hand ends, or a listed player is to act
  hero AhKd    hole cards of the player to act (this decision only; 'hero -' to clear)
  cards pN AhKd  player N's cards for the whole hand, used whenever N is to act ('cards pN -' clears,
               'cards' lists; 'reset' clears all); 'hero' overrides them for one decision
  style pN NAME  player N plays a real-data style ('style pN -' = unknown; 'style' lists them)
  why [AsKd 7c2d]  what changes the decision (what-ifs; optional hands to compare)
  show         actions, stacks, bets, pot            undo       remove the last action   reset   new hand
  next | goto K | end  step through a hand loaded with 'play --load FILE --hand N'
  argmax|sample  prediction mode (a / auto: argmax only for players with cards)                    help       this text           quit"""


def load_hand(path: str, n: int) -> dict:
    """Hand n (1-based) of a .phhs file (e.g. a practice session's): table settings, actions, hole cards, names."""
    import re

    from pokerkit import HandHistory

    with open(path, "rb") as f:
        hands = list(HandHistory.load_all(f))
    if not 1 <= n <= len(hands):
        raise ValueError(f"{path} has {len(hands)} hands; --hand must be 1..{len(hands)}")
    h = hands[n - 1]
    m = re.search(r"\((\w+) (\d+NLH)", h.venue or "")
    acts = [a.split("#")[0].strip() for a in h.actions]
    holes = {int(a.split()[2][1:]): a.split()[3] for a in acts if a.startswith("d dh") and "?" not in a.split()[3]}
    return dict(stacks=[float(v) for v in h.starting_stacks], sb=float(h.blinds_or_straddles[0]),
                bb=float(h.blinds_or_straddles[1]), site=m.group(1) if m else None, stakes=m.group(2) if m else None,
                actions=[a for a in acts if not a.startswith("d dh") and " sm" not in a], holes=holes,
                players=list(h.players or []), count=len(hands))


def _actor(P: Predictor, base: dict, acts: list[str]) -> int | None:
    """1-based index of the player to act after `acts` (None: nobody)."""
    st = P._replay(GameState(**base, actions=acts), need_actor=False)[0]
    return None if st.actor_index is None else st.actor_index + 1


def _positions(n: int) -> list[str]:
    """Seat labels in the API's order: PHH order, except heads-up where p1 is the big blind."""
    return ["BB", "BTN/SB"] if n == 2 else position_labels(n)


def _status(P: Predictor, base: dict, acts: list[str]) -> str:
    """Prompt tail: who is to act, their position and the amount to call; else what the hand needs next."""
    st = P._replay(GameState(**base, actions=acts), need_actor=False)[0]
    i = st.actor_index
    if i is None:
        note = _no_actor_note(st) or ""
        return "hand over" if note.startswith("hand over") else note.split(" (")[0].replace("street complete: ", "")
    owe = min(max(st.bets) - st.bets[i], st.stacks[i])
    stack = f"{float(st.stacks[i]):g}" if base["players"][i].get("stack") is not None else "?"
    return (f"p{i + 1} ({_positions(len(st.stacks))[i]}) to act, stack {stack}, "
            + (f"{float(owe):g} to call" if owe else "check"))


def _table(P: Predictor, base: dict, acts: list[str], hole: dict[int, str]) -> list[str]:
    """The table after `acts`: per player stack behind, chips in this street, folded / to act, known cards; the pot."""
    st = P._replay(GameState(**base, actions=acts), need_actor=False)[0]
    n = len(st.stacks)
    pos = dict(enumerate(_positions(n)))
    known = [p.get("stack") is not None for p in base["players"]]
    rows = []
    for i in range(n):
        stack = f"{float(st.stacks[i]):g}" if known[i] else "?"
        bet = f"  in {float(st.bets[i]):g}" if st.bets[i] else ""
        tags = [t for t, on in [("folded", not st.statuses[i]), ("all-in", st.statuses[i] and known[i]
                and st.stacks[i] == 0), ("to act", st.actor_index == i)] if on]
        cards = f"  {hole[i + 1]}" if i + 1 in hole else ""
        rows.append(f"  p{i + 1} {pos.get(i, ''):6} stack {stack:>8}{bet}{cards}" + (f"  ({', '.join(tags)})" if tags else ""))
    board = "".join(repr(c[0]) if isinstance(c, list) else repr(c) for c in st.board_cards)
    rows.append(f"  pot {float(st.total_pot_amount):g}" + (f"  board {board}" if board else ""))
    return rows


def _phh_action(d) -> str:
    """A Decision as a PHH action of its player."""
    if d.action in ("fold", "check", "call"):
        return f"p{d.player} " + ("f" if d.action == "fold" else "cc")
    if d.amount is None:
        raise ValueError(f"p{d.player} goes all-in with an unknown stack: enter the amount yourself")
    return f"p{d.player} cbr {d.amount:g}"


def _act_mode(mode: str, cards: str | None) -> str:
    """Mode for a model action ('a', 'auto'): argmax only for players whose cards are known. Without cards the
    most likely action averages over every hand they could hold, which is nearly always a fold preflop, so those
    players draw (sample) instead."""
    return mode if cards else "sample"


def _describe(d, drawn: bool = False) -> str:
    """One line for an automatic action: who, what, and how likely the model made it."""
    what = {"fold": "folds", "check": "checks", "call": f"calls {d.amount:g}" if d.amount else "calls",
            "bet": f"bets {d.amount:g}" if d.amount is not None else "bets all-in",
            "raise": f"raises to {d.amount:g}" if d.amount is not None else "raises all-in"}[d.action]
    p = d.action_probs.get(d.action, d.action_probs.get({"check": "call", "bet": "raise"}.get(d.action, d.action)))
    return f"  p{d.player} ({d.position}) {what}" + (f"  ({p:.0%})" if p is not None else "") \
        + ("  [cards]" if d.used_cards else "") + ("  [drawn: no cards]" if drawn else "")


def _no_actor_note(st) -> str | None:
    """Why nobody is to act after an action (None: someone is). Either a street is complete (deal the next board
    card), or the hand has no decisions left: everyone else folded, the river betting was completed, or an all-in was
    called (the replay then goes straight to the showdown; the rest of the board changes no decision)."""
    if st.actor_index is not None:
        return None
    if not st.status or st.showdown_index is not None:
        return "hand over: no decisions left. 'reset' for a new hand, 'undo' to change the last action"
    if st.can_deal_board():
        return "street complete: deal " + {0: "the flop ('d db' + 3 cards)", 3: "the turn ('d db' + 1 card)",
                                           4: "the river ('d db' + 1 card)"}.get(len(st.board_cards), "the next board card")
    return "nobody is to act"


def cmd_play(a, P: Predictor) -> int:
    base, acts, hero, mode = _base(a), [], a.hero, a.mode
    hole: dict[int, str] = {}                                           # cards pN: kept for the whole hand
    loaded: list[str] = []                                              # a hand from --load, stepped with next/goto
    GameState(**base, hero_cards=hero)                                  # bad table options: fail now
    print(f"{len(base['players'])} players, {base['stakes']} ({base['site']}); p1 = small blind"
          + (" (heads-up: p1 = BIG blind)" if len(base["players"]) == 2 else "") + ". 'help' for commands.")
    if getattr(a, "loaded", None):
        L = a.loaded
        loaded, hole = L["actions"], dict(L["holes"])
        names = ", ".join(f"p{k + 1} = {x}" for k, x in enumerate(L["players"]))
        print(f"loaded hand {a.hand} of {a.load} ({len(loaded)} actions; every player's cards set). "
              + (names + ". " if names else "") + "'next' = one action, 'goto K' = first K actions, 'end' = all.")
    while True:
        try:
            tags = ([f"hero {hero}"] if hero else []) + [f"p{k} {c}" for k, c in sorted(hole.items())]
            line = input(f"[{len(acts)} actions{', ' + ', '.join(tags) if tags else ''}] {_status(P, base, acts)} > ")
            line = line.strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        cmd = line.split()
        try:
            if cmd[0] in ("quit", "exit", "q"):
                return 0
            if cmd[0] == "help":
                print(HELP)
            elif cmd[0] in ("show", "table"):
                print("  " + (", ".join(acts) or "(no actions)"))
                print("\n".join(_table(P, base, acts, hole)))
            elif cmd[0] == "reset":
                acts, hero, hole = [], None, {}
            elif cmd[0] in ("next", "goto", "end"):
                if not loaded:
                    raise ValueError("no hand loaded (play --load FILE --hand N)")
                if cmd[0] == "next" and acts != loaded[:len(acts)]:
                    raise ValueError("the actions differ from the loaded hand: use 'goto K' to go back to it")
                k = len(acts) + 1 if cmd[0] == "next" else len(loaded) if cmd[0] == "end" else int(cmd[1])
                acts = loaded[:max(0, min(k, len(loaded)))]
                print("  " + (", ".join(acts) or "(no actions)") + ("" if len(acts) < len(loaded) else "  [end of hand]"))
            elif cmd[0] == "undo":
                acts = acts[:-1]
                print("  " + (", ".join(acts) or "(no actions)"))
            elif cmd[0] in ("argmax", "sample"):
                mode = cmd[0]
            elif cmd[0] == "hero":
                h = None if len(cmd) < 2 or cmd[1] == "-" else cmd[1]
                GameState(**base, actions=acts, hero_cards=h)           # validate first
                hero = h
            elif cmd[0] == "cards":
                n = len(base["players"])
                if len(cmd) == 1:
                    print("  " + (", ".join(f"p{k} {c}" for k, c in sorted(hole.items())) or "(no cards set)"))
                    continue
                if len(cmd) != 3 or not cmd[1].startswith("p") or not cmd[1][1:].isdigit() \
                        or not 1 <= int(cmd[1][1:]) <= n:
                    raise ValueError(f"usage: cards pN AhKd (or -), N = 1..{n}")
                k = int(cmd[1][1:])
                if cmd[2] == "-":
                    hole.pop(k, None)
                    continue
                GameState(**base, actions=acts, hero_cards=cmd[2])     # card format, not on the board
                taken = {c[i:i + 2] for j, c in hole.items() if j != k for i in (0, 2)}
                clash = [cmd[2][i:i + 2] for i in (0, 2) if cmd[2][i:i + 2] in taken]
                if clash:
                    raise ValueError(f"{', '.join(clash)} already given to another player")
                hole[k] = cmd[2]
            elif cmd[0] == "style":
                if len(cmd) == 1:
                    print("  styles: " + ", ".join(style_names()))
                    print("  seats: " + ", ".join(f"p{k + 1} {p.get('style') or '-'}" for k, p in
                                                  enumerate(base["players"])))
                    continue
                if len(cmd) != 3 or not cmd[1].startswith("p") or not cmd[1][1:].isdigit() \
                        or not 1 <= int(cmd[1][1:]) <= len(base["players"]):
                    raise ValueError("usage: style pN NAME (or -)")
                k, name = int(cmd[1][1:]) - 1, cmd[2]
                players = [dict(p) for p in base["players"]]
                if name == "-":
                    players[k].pop("stats", None)
                    players[k].pop("style", None)
                else:
                    players[k].update(stats=style_stats(name, base["site"], base["stakes"]), style=name)
                base = dict(base, players=players)
                print(f"  p{k + 1}: {name if name != '-' else 'unknown player'}")
            elif cmd[0] == "why":
                st = GameState(**base, actions=acts, hero_cards=hero or hole.get(_actor(P, base, acts)))
                for h in cmd[1:]:
                    GameState(**base, actions=acts, hero_cards=h)       # validate the comparison hands
                print(format_explain(explain(P, st, vs_hands=cmd[1:])))
            elif cmd[0] in ("?", "a"):
                cards = hero or hole.get(_actor(P, base, acts))
                m = _act_mode(mode, cards) if cmd[0] == "a" else mode
                d = P.predict(GameState(**base, actions=acts, hero_cards=cards), mode=m, n_reasons=a.reasons)
                print(format_decision(d, a.reasons > 0))
                if m != mode:
                    print("  (no cards for this player: action drawn at random, not the most likely one)")
                if cmd[0] == "a":
                    act = _phh_action(d)
                    acts, hero = acts + [act], None
                    print(f"  added: {act}")
            elif cmd[0] == "auto":
                n = len(base["players"])
                stop = set()
                for t in cmd[1:]:
                    if not (t.startswith("p") and t[1:].isdigit() and 1 <= int(t[1:]) <= n):
                        raise ValueError(f"usage: auto [pN ...] (players to stop at, N = 1..{n})")
                    stop.add(int(t[1:]))
                for _ in range(500):                                    # a hand never needs this many
                    who = _actor(P, base, acts)
                    if who is None or who in stop:
                        break
                    cards = hero or hole.get(who)
                    m = _act_mode(mode, cards)
                    d = P.predict(GameState(**base, actions=acts, hero_cards=cards), mode=m, n_reasons=0)
                    acts, hero = acts + [_phh_action(d)], None
                    print(_describe(d, drawn=m != mode))
                note = _no_actor_note(P._replay(GameState(**base, actions=acts), need_actor=False)[0])
                print(f"  ({note})" if note else f"  (stopped: p{who} to act)")
            else:
                if cmd[0] in ("f", "cc", "cbr"):                       # shorthand for the player to act
                    who = _actor(P, base, acts)
                    if who is None:
                        raise ValueError("nobody is to act")
                    line = f"p{who} {line}"
                if line.startswith("d db"):
                    dealt = line.split()[-1]
                    held = {dealt[i:i + 2] for i in range(0, len(dealt), 2)} & {
                        c[i:i + 2] for c in hole.values() for i in (0, 2)}
                    if held:
                        raise ValueError(f"{', '.join(sorted(held))} already in a player's cards ('cards' lists them)")
                new = acts + [line]
                st = P._replay(GameState(**base, actions=new), need_actor=False)[0]   # legality check
                acts, hero = new, None if not line.startswith("d ") else hero
                note = _no_actor_note(st)
                if note:
                    print(f"  ({note})")
        except ValueError as e:
            msg = str(e)
            print("  error: " + (msg.splitlines()[0] if "validation error" not in msg else
                                     " ".join(m.strip() for m in msg.splitlines()[1:3])))


WEB_SETTINGS = Path("sessions/web_settings.json")


def _web_practice(a, P, styles, save, argv) -> int:
    """practice / session --web: start from the last settings used in the browser (options typed on the command
    line win), and let the page start new tables (each with its own save file)."""
    import datetime

    from poker_player.practice import RANDOM, Practice
    from poker_player.web import Bridge, serve

    given = {t.split("=")[0] for t in (argv if argv is not None else sys.argv[1:]) if t.startswith("--")}
    s = {}
    if WEB_SETTINGS.exists():
        try:
            s = json.loads(WEB_SETTINGS.read_text())
        except (OSError, ValueError):
            s = {}
    cfg = {"mode": a.cmd, "players": a.players, "seat": a.seat, "site": a.site, "stakes": a.stakes,
           "stacks": [a.stack] * a.players, "styles": styles or [RANDOM] * a.players, "delay": a.delay}
    for key, opts in [("players", ["--players"]), ("seat", ["--seat"]), ("site", ["--site"]),
                      ("stakes", ["--stakes"]), ("delay", ["--delay"]), ("stacks", ["--stack", "--players"]),
                      ("styles", ["--style", "--styles", "--players"])]:
        if key in s and not given & set(opts):
            cfg[key] = s[key]
    if cfg["seat"] > cfg["players"] or len(cfg["stacks"]) != cfg["players"] or len(cfg["styles"]) != cfg["players"]:
        cfg.update(seat=min(cfg["seat"], cfg["players"]))
        cfg["stacks"] = (cfg["stacks"] + [a.stack] * cfg["players"])[:cfg["players"]]
        cfg["styles"] = (cfg["styles"] + [RANDOM] * cfg["players"])[:cfg["players"]]
    folder = Path(save).parent if save else None
    first = [True]

    def factory(c: dict, inp, out) -> Practice:
        n = int(c["players"])
        if c.get("mode") not in ("practice", "session"):
            raise ValueError("mode must be practice or session")
        if folder is None:
            path = None
        elif first[0]:
            path = save
        else:
            stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
            path = folder / f"{stamp}-{c['mode']}.phhs"
            k = 2
            while path.exists():
                path = folder / f"{stamp}-{k}-{c['mode']}.phhs"
                k += 1
        pr = Practice(P, n, int(c["seat"]), str(c["site"]), str(c["stakes"]), [float(v) for v in c["stacks"]],
                      list(c["styles"]), carry=c["mode"] == "session",
                      seed=a.seed if first[0] else None,             # --seed repeats the first table only
                      save=path, inp=inp, out=out)
        first[0] = False
        return pr

    bridge = Bridge(float(cfg["delay"]))
    pr = factory(cfg, bridge.inp, bridge.out)
    if s and not given & {"--players", "--seat", "--site", "--stakes", "--stack", "--style", "--styles"}:
        print(f"Using the last browser settings ({WEB_SETTINGS}); change them on the page.", file=sys.stderr)
    return serve(pr, bridge, a.port, open_browser=not a.no_browser, factory=factory, settings_path=WEB_SETTINGS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m poker_player.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--players", type=int, default=6, help="number of players (2-10)")
    common.add_argument("--stack", type=_stack_arg, default=100.0,
                        help="everyone's stack in chips ('?' = unknown, IPN only); a comma list = --stacks")
    common.add_argument("--stacks", type=lambda s: [_stack(x) for x in s.split(",")],
                        help="per-player stacks, p1 first ('?' = unknown, IPN only)")
    common.add_argument("--bb", type=float, default=1.0, help="big blind (chips)")
    common.add_argument("--sb", type=float, default=None, help="small blind (default bb/2; 25NL: 0.4 x bb, as $0.10/$0.25)")
    common.add_argument("--ante", type=float, default=0.0)
    common.add_argument("--site", default="PS", choices=SITES, help="PS PokerStars, FTP Full Tilt, IPN iPoker, ONG "
                        "Ongame, PTY Party, ABS Absolute (default PS)")
    common.add_argument("--stakes", default="100NLH", choices=STAKES)
    common.add_argument("--hero", help="cards of the player to act, e.g. AhKd")
    styles = ", ".join(style_names())
    common.add_argument("--style", help=f"every player plays this real-data style ({styles}); default: unknown "
                        "players (the site x stakes average new player)")
    common.add_argument("--styles", help="style per player, p1 first, '?' = unknown, e.g. "
                        "'?,tight-aggressive,loose-passive,?,?,maniac'")
    common.add_argument("--mode", choices=["sample", "argmax"], default="argmax")
    common.add_argument("--reasons", type=int, default=5, help="top reasons to show (0 = none)")
    common.add_argument("--device", default=None, help="torch device for the preflop policy (default: cuda if any)")
    p = sub.add_parser("predict", parents=[common], help="one decision")
    p.add_argument("--actions", help='comma separated, e.g. "p3 f, p4 cbr 3"')
    p.add_argument("--state", help="GameState JSON file (overrides the table options)")
    p.add_argument("--json", action="store_true", help="print the Decision as JSON")
    p.add_argument("--samples", type=int, default=0, help="sample N decisions and show frequencies")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--explain", action="store_true",
                   help="also show what-ifs: how the decision changes with cards, player types, stacks, bet, stakes")
    p.add_argument("--vs-hands", help="with --explain: other hands to compare, e.g. AsKd,7c2d")
    pl = sub.add_parser("play", parents=[common], help="interactive: build a hand step by step")
    pl.add_argument("--load", help="a .phhs file (e.g. saved by practice / session) to step through")
    pl.add_argument("--hand", type=int, default=1, help="with --load: which hand (1-based)")
    prac = argparse.ArgumentParser(add_help=False)
    prac.add_argument("--players", type=int, default=6, help="number of players (2-10)")
    prac.add_argument("--seat", type=int, default=1, help="your seat, 1..players (the button moves every hand)")
    prac.add_argument("--stack", type=_one_stack_bb, default=100.0, help="starting stack in big blinds (default 100)")
    prac.add_argument("--site", default="PS", choices=SITES)
    prac.add_argument("--stakes", default="100NLH", choices=STAKES, help="sets the blinds in dollars (100NLH = 0.5/1)")
    prac.add_argument("--style", help=f"every opponent plays this style ({styles}); default: a random real mix")
    prac.add_argument("--styles", help="style per seat, seat 1 first ('?' = no history; your seat is ignored)")
    prac.add_argument("--seed", type=int, default=None, help="for repeatable deals")
    prac.add_argument("--device", default=None)
    prac.add_argument("--save", help="hand history file (.phhs, every hand with all hole cards); default "
                      "sessions/<date-time>-<mode>.phhs")
    prac.add_argument("--no-save", action="store_true", help="do not save the hands")
    prac.add_argument("--web", action="store_true", help="play in the browser (local page at http://127.0.0.1:PORT)")
    prac.add_argument("--port", type=int, default=8765, help="with --web (0 = any free port)")
    prac.add_argument("--delay", type=float, default=0.6, help="with --web: seconds between opponents' actions")
    prac.add_argument("--no-browser", action="store_true", help="with --web: print the URL, do not open a browser")
    sub.add_parser("practice", parents=[prac], help="play one seat against the model; stacks reset every hand")
    sub.add_parser("session", parents=[prac], help="like practice, but stacks carry over and busted players rebuy")
    st = sub.add_parser("stats", help="your long-run results, stats and leaks over saved practice / session files")
    st.add_argument("files", nargs="*", help="saved .phhs files (default: every file in sessions/)")
    st.add_argument("--min-spot", type=int, default=3, help="decisions of a kind needed to list it as a leak")
    st.add_argument("--web", action="store_true", help="open the review page (charts, stats, hand replays)")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "stats" and a.web:
        from poker_player.web import serve_review
        return serve_review(a.files or None, a.port, not a.no_browser)
    if a.cmd == "stats":
        import glob

        from poker_player.practice import session_stats
        files = sorted({f for pat in (a.files or ["sessions/*.phhs"]) for f in (glob.glob(pat) or [pat])})
        if not files:
            print("no saved sessions in sessions/ (python -m poker_player.cli practice saves there)", file=sys.stderr)
            return 2
        try:
            print("\n".join(session_stats(files, a.min_spot)))
        except OSError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        return 0
    if a.cmd in ("predict", "play") and isinstance(a.stack, list):
        if a.stacks:
            ap.error("give either --stack with a list or --stacks, not both")
        a.stacks, a.stack = a.stack, 100.0
    if a.cmd in ("practice", "session"):
        note = _depth_note([a.stack])
    elif a.cmd in ("predict", "play") and not getattr(a, "load", None):
        note = _depth_note([v / a.bb for v in (a.stacks or [a.stack] * a.players) if v is not None])
    else:
        note = None
    if note:
        print(note, file=sys.stderr)
    if a.cmd in ("practice", "session"):
        from poker_player.practice import Practice
        try:
            styles = _seat_styles(a, a.players) if (a.style or a.styles) else None
            P = Predictor(device=a.device)
            if a.no_save:
                save = None
            else:
                import datetime
                stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                save = a.save or f"sessions/{stamp}-{a.cmd}.phhs"
            if a.web:
                return _web_practice(a, P, styles, save, argv)
            return Practice(P, a.players, a.seat, a.site, a.stakes, a.stack, styles, carry=a.cmd == "session",
                            seed=a.seed, save=save).run()
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if a.cmd == "play" and a.mode == "argmax" and "--mode" not in (argv or sys.argv):
        a.mode = "sample"
    if a.cmd == "play" and a.load:
        try:
            a.loaded = load_hand(a.load, a.hand)
        except (ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        L = a.loaded
        a.players, a.stacks, a.bb, a.sb = len(L["stacks"]), L["stacks"], L["bb"], L["sb"]
        a.site, a.stakes = L["site"] or a.site, L["stakes"] or a.stakes
    try:
        P = Predictor(device=a.device)
        return cmd_predict(a, P) if a.cmd == "predict" else cmd_play(a, P)
    except ValueError as e:                      # pydantic ValidationError is a ValueError
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
