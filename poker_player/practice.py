"""Practice against the model (CLI `practice` and `session`): you take one seat, the model plays the others.

    python -m poker_player.cli practice --players 6 --seat 4             # stacks reset every hand
    python -m poker_player.cli session  --players 6 --seat 4             # stacks carry over; busted players rebuy

Every hand deals real shuffled cards to everyone; you see only yours. Opponents act on their own hole cards through
the card models (as in the simulator: sampled actions and sizes), the board is dealt for you, and showdowns reveal the
hands that pokerkit shows. Opponents' stats update after every hand from what they and you did, as in the simulator.
Opponents' styles: --style / --styles (seat 1 first; your seat's entry is ignored), else each opponent is drawn from
the real-data styles by their share of real 6-max hands and kept hidden until the session summary.

Your actions: f(old), c(heck/all), b X / r X / cbr X (bet or raise TO X), allin. Also hint (what a typical player
would do with your hand: the model's probabilities), show (the table), session (your results), help, quit.
After each hand a short review compares your decisions with the model's probabilities.

The opponents are the 2009 online player pool (mostly small-stakes regulars and recreational players), not a solver;
a win rate here means beating that pool. For study and practice, not for real-time assistance in online play.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from poker_player.features import EVENT_COLS, STAT_DEF
from poker_player.replay import position_labels
from poker_player.sim import STAT_ROW_COLS, History, Profiles, Table, _fmt, hand_rows, phh
from poker_player.styles import classify

RARE = 0.10            # an action typical players took less often than this is marked rare


def review_path(save: Path) -> Path:
    """Where a session's per-decision review is kept, next to its .phhs."""
    return Path(save).with_suffix(".review.jsonl")


HELP = """  f / fold          fold                          c / check / call   check or call
  b X / r X / cbr X  bet or raise TO X             allin              all-in (or call if raising is not allowed)
  hint              what a typical player would do with your hand (model probabilities)
  show              the table: stacks, bets, folded, board, pot     session   your results and stats so far
  help              this text                                       quit      end the session"""


def _labels(n: int) -> list[str]:
    """Positions in PHH order as the API names them (heads-up: p1 is the big blind)."""
    return ["BB", "BTN/SB"] if n == 2 else position_labels(n)


def _cards(c: str) -> str:
    return " ".join(c[k:k + 2] for k in range(0, len(c), 2))


class _Table(Table):
    """Simulator table whose stacks can carry over between hands, with automatic rebuys when a player busts."""

    carry = False

    def hand_stacks(self) -> list[float]:
        if not self.carry:
            return super().hand_stacks()
        out = []
        for name in self.order:
            v = self.bank.get(name, self.stack)
            if v <= 0:
                v = self.stack
                self.rebuys[name] = self.rebuys.get(name, 0) + 1
                self.rebought.append(name)
            out.append(v)
        return out


class Practice:
    def __init__(self, P, n: int = 6, seat: int = 1, site: str = "PS", stakes: str = "100NLH", stack_bb: float = 100,
                 styles: list[str | None] | None = None, carry: bool = False, seed: int | None = None,
                 inp=None, out=None, save: str | Path | None = None):
        if not 2 <= n <= 10 or not 1 <= seat <= n:
            raise ValueError(f"--seat must be 1..{n} and --players 2..10")
        warnings.filterwarnings("ignore", message="A card being dealt", category=UserWarning)
        self.P, self.n, self.seat, self.carry = P, n, seat, carry
        self.inp = inp or (lambda prompt: input(prompt))            # looked up at call time (tests patch input)
        self.out = out or (lambda text: print(text))
        self.rng = np.random.default_rng(seed)
        pop = P.population["by_site_stakes"].get(f"{site}|{stakes}", P.population["overall_median"])
        self.history = History(pop)
        self.hidden = styles is None
        if styles is None:                                      # a realistic table: styles by their real share
            data = json.loads((Path(__file__).parent / "styles.json").read_text())["styles"]
            names = list(data)
            w = np.array([data[s]["hand_share"] for s in names])
            styles = [str(self.rng.choice(names, p=w / w.sum())) for _ in range(n)]
        styles = list(styles)
        styles[seat - 1] = None
        self.styles = styles
        used = [s for s in styles if s]
        profiles = Profiles.from_styles(used, site, stakes) if used else None
        index = {s: k for k, s in enumerate(profiles.player)} if profiles is not None else {}
        seat_profiles = [index[s] if s else None for s in styles] if profiles is not None else None
        self.t = _Table(0, n, site, stakes, stack_bb, np.random.default_rng(self.rng.integers(2 ** 32)),
                        self.history, profiles, False, seat_profiles)
        self.t.carry, self.t.bank, self.t.rebuys, self.t.rebought = carry, {}, {}, []
        self.seat_of = {name: k + 1 for k, name in enumerate(self.t.names)}
        self.hero = self.t.names[seat - 1]
        self.hands, self.net, self.bb = 0, 0.0, self.t.bb
        self.ev0 = {k: v.copy() for k, v in self.history.ev.items()}     # styles' seeded counts: not this session
        self.nets: dict[str, float] = {}
        self.save = Path(save) if save else None

    # ------------------------------------------------------------------ display
    def who(self, i: int) -> str:
        name = self.t.order[i]
        pos = _labels(self.n)[i]
        return f"You ({pos})" if name == self.hero else f"Seat {self.seat_of[name]} ({pos})"

    def says(self, i: int, verb_phrase: str) -> str:
        """'Seat 3 (BTN) raises to 9' / 'You (BTN) raise to 9': the verb agrees with you."""
        if self.t.order[i] == self.hero:
            first, _, rest = verb_phrase.partition(" ")
            first = {"folds": "fold", "checks": "check", "calls": "call", "bets": "bet", "raises": "raise",
                     "shows": "show", "mucks": "muck"}.get(first, first)
            verb_phrase = f"{first} {rest}".rstrip()
        return f"{self.who(i)} {verb_phrase}"

    def describe(self, i: int, act: str, bets, stacks) -> str:
        """`act` (a PHH action of player i) in words, with the table as it was before the action."""
        owe = min(max(bets) - bets[i], stacks[i])
        kind = act.split()[1]
        if kind == "f":
            return "folds"
        if kind == "cc":
            return "checks" if owe == 0 else f"calls {_fmt(float(owe))}" + (" (all-in)" if owe == stacks[i] else "")
        x = float(act.split()[2])
        allin = " (all-in)" if abs(x - float(bets[i] + stacks[i])) < 0.005 else ""
        return (f"bets {_fmt(x)}" if max(bets) == 0 else f"raises to {_fmt(x)}") + allin

    def board(self) -> str:
        return _cards("".join(repr(c[0]) if isinstance(c, list) else repr(c) for c in self.t.st.board_cards))

    def show(self) -> None:
        st, t = self.t.st, self.t
        for k, name in enumerate(t.names):
            i = t.order.index(name)
            tags = [x for x, on in [("folded", not st.statuses[i]), ("to act", st.actor_index == i)] if on]
            bet = f"  in {_fmt(float(st.bets[i]))}" if st.bets[i] else ""
            who = "You   " if name == self.hero else f"Seat {k + 1}"
            self.out(f"  {who} {_labels(self.n)[i]:6} stack {_fmt(float(st.stacks[i])):>8}{bet}"
                     + (f"  {_cards(t.holes[i])}" if name == self.hero else "") + (f"  ({', '.join(tags)})" if tags else ""))
        self.out(f"  pot {_fmt(float(st.total_pot_amount))}" + (f"  board {self.board()}" if st.board_cards else ""))

    def snapshot(self) -> dict:
        """The table as data (for the browser view): seats in physical order, board, pot, your pending decision.
        Hidden cards stay hidden: only yours and those shown at showdown are included."""
        t, st = self.t, self.t.st
        out = {"players": self.n, "seat": self.seat, "hand": self.hands + (1 if st is not None and st.status else 0),
               "hands_done": self.hands, "net": self.net, "bb": self.bb, "sb": t.sb, "stakes": t.stakes,
               "site": t.site, "mode": "session" if self.carry else "practice", "seats": [], "board": [], "pot": 0.0,
               "in_hand": bool(st is not None and st.status), "pending": getattr(self, "pending", None)}
        if st is None:
            return out
        shown = {int(p[0][1:]) - 1: p[2] for p in (a.split() for a in t.actions) if len(p) == 3 and p[1] == "sm"}
        labels = _labels(self.n)
        for k, name in enumerate(t.names):
            i = t.order.index(name)
            mine = name == self.hero
            out["seats"].append({
                "seat": k + 1, "you": mine, "position": labels[i], "stack": float(st.stacks[i]),
                "bet": float(st.bets[i]), "folded": not st.statuses[i], "to_act": st.actor_index == i,
                "button": i == self.n - 1, "net": self.nets.get(name, 0.0),
                "cards": t.holes[i] if mine or i in shown else None})
        out["board"] = [repr(c[0]) if isinstance(c, list) else repr(c) for c in st.board_cards]
        out["pot"] = float(st.total_pot_amount)
        return out

    def counts(self, name: str) -> dict:
        """This session's event counts of a player (seeded style history excluded)."""
        e = self.history.ev.get(name, np.zeros(len(EVENT_COLS))) - self.ev0.get(name, 0)
        return dict(zip(EVENT_COLS, e))

    def rates(self, name: str) -> dict:
        """Raw rates over this session (None where there was no chance yet)."""
        E = self.counts(name)
        E["hands"] = self.hands          # everyone is dealt every hand (a walk has no decision row, but counts)
        r = {s: (E[m] / E[o] if E[o] else None) for s, (m, o, _) in STAT_DEF.items()}
        r["hands"] = self.hands
        return r

    def stats_lines(self, reveal: bool = True) -> list[str]:
        """Your stats, the closest real style, and every seat's numbers this session."""
        pct = lambda v: f"{v:5.0%}" if v is not None else "    -"           # noqa: E731
        af = lambda v: f"{v:4.1f}" if v is not None else "   -"             # noqa: E731
        me = self.rates(self.hero)
        L = [f"  your play ({me['hands']} hands): VPIP {pct(me['vpip']).strip()}, PFR {pct(me['pfr']).strip()}, "
             f"3-bet {pct(me['threebet']).strip()}, limp {pct(me['limp']).strip()}, c-bet {pct(me['cbet']).strip()}, "
             f"fold to 3-bet {pct(me['fold_to_3bet']).strip()}, AF {af(me['af']).strip()}"]
        style = classify(self.history.stats(self.hero))
        L.append(f"  closest real style: {style}" + ("" if me["hands"] >= 100 else
                 f" (only {me['hands']} hands: stats are pulled toward the average player, read it as a hint)"))
        L.append("  seat     style              hands   VPIP   PFR  3-bet    AF      net")
        for k, name in enumerate(self.t.names):
            r = self.rates(name)
            who = "You   " if name == self.hero else f"Seat {k + 1}"
            st = "-" if name == self.hero else (self.styles[k] or "no history") if reveal else "?"
            L.append(f"  {who}   {st:17} {r['hands']:6d}  {pct(r['vpip'])} {pct(r['pfr'])} {pct(r['threebet'])}  "
                     f"{af(r['af'])}  {self.nets.get(name, 0.0):+8.2f}")
        return L

    def write_hand(self, rec: dict) -> None:
        """Append the hand (all hole cards, PHH) to the save file; players named 'You' / 'Seat N'."""
        if self.save is None:
            return
        named = dict(rec, players=["You" if p == self.hero else f"Seat {self.seat_of[p]}" for p in rec["players"]])
        self.save.parent.mkdir(parents=True, exist_ok=True)
        with open(self.save, "a") as f:
            f.write(phh(named, self.t.site, self.t.stakes, self.hands) + "\n")

    def summary(self, final: bool = False) -> None:
        bb100 = self.net / self.bb / self.hands * 100 if self.hands else 0.0
        self.out(f"  {self.hands} hands, you {self.net:+.2f} ({self.net / self.bb:+.1f} bb, {bb100:+.1f} bb/100)"
                 + (f", your rebuys {self.t.rebuys.get(self.hero, 0)}" if self.carry else ""))
        if not final and self.hands:
            for line in self.stats_lines(reveal=not self.hidden):
                self.out(line)
        if final:
            if self.carry and any(v for k, v in self.t.rebuys.items() if k != self.hero):
                self.out("  table rebuys: " + ", ".join(f"Seat {self.seat_of[k]} {v}" for k, v in
                                                      sorted(self.t.rebuys.items(), key=lambda kv: self.seat_of[kv[0]])
                                                      if k != self.hero))
            self.out("  opponents: " + ", ".join(f"Seat {k + 1} {s or 'no history'}" for k, s in enumerate(self.styles)
                                                  if k != self.seat - 1))
            if self.hands:
                for line in self.stats_lines():
                    self.out(line)
            if self.save is not None and self.save.exists():
                self.out(f"  hands saved to {self.save} (replay one: python -m poker_player.cli play --load "
                         f"{self.save} --hand N)")

    # ------------------------------------------------------------------ your decisions
    def ask(self, ref) -> SimpleNamespace | None:
        """Read your action (None = quit). `ref` is the model's view of your spot (hint and review)."""
        st, i = self.t.st, self.t.st.actor_index
        owe = min(max(st.bets) - st.bets[i], st.stacks[i])
        can_raise = st.can_complete_bet_or_raise_to()
        lo = float(st.min_completion_betting_or_raising_to_amount) if can_raise else None
        hi = float(st.max_completion_betting_or_raising_to_amount) if can_raise else None
        board = f" | board {self.board()}" if st.board_cards else ""
        prompt = (f"[{ref.street}{board} | pot {_fmt(float(st.total_pot_amount))} | you {_labels(self.n)[i]} "
                  f"{_cards(self.t.holes[i])}, stack {_fmt(float(st.stacks[i]))}, "
                  + (f"{_fmt(float(owe))} to call" if owe else "check") + "] > ")
        self.pending = {"to_call": float(owe), "can_raise": bool(can_raise), "min": lo, "max": hi,
                        "bet": float(st.bets[i]), "max_bet": float(max(st.bets)), "street": ref.street,
                        "hint": {"probs": ref.action_probs, "chosen": ref.action, "amount": ref.amount,
                                 "sizes": [{"bucket": z["bucket"], "p": z["prob"], "to": z.get("raise_to")}
                                           for z in ref.sizes]}}
        while True:
            try:
                line = self.inp(prompt).strip().lower()
            except (EOFError, KeyboardInterrupt):
                return None
            cmd = line.split()
            if not cmd:
                continue
            c = cmd[0]
            if c in ("quit", "q", "exit"):
                return None
            if c in ("help", "h"):
                self.out(HELP)
            elif c in ("hint", "?"):
                from poker_player.cli import format_decision
                self.out(format_decision(ref, False))
            elif c in ("show", "table"):
                self.show()
            elif c in ("session", "stats"):
                self.summary()
            elif c in ("f", "fold"):
                if owe == 0:
                    self.out("  nothing to call: check ('c') is free")
                    continue
                return SimpleNamespace(action="fold", amount=None, act="f")
            elif c in ("c", "cc", "k", "x", "check", "call"):
                return SimpleNamespace(action="call" if owe else "check", amount=None, act="cc")
            elif c in ("allin", "all-in", "shove", "jam"):
                if can_raise:
                    return SimpleNamespace(action="raise", amount=hi, act="cbr")
                return SimpleNamespace(action="call", amount=None, act="cc")
            elif c in ("b", "r", "bet", "raise", "cbr"):
                if not can_raise:
                    self.out("  raising is not possible here: call ('c') or fold ('f')")
                    continue
                try:
                    x = float(cmd[1])
                except (IndexError, ValueError):
                    self.out(f"  give the amount to bet/raise TO, e.g. '{c} {_fmt(lo)}' (legal {_fmt(lo)}-{_fmt(hi)})")
                    continue
                if not lo - 1e-9 <= x <= hi + 1e-9:
                    self.out(f"  legal: {_fmt(lo)} to {_fmt(hi)} (all-in {_fmt(hi)})")
                    continue
                return SimpleNamespace(action="raise", amount=x, act="cbr")
            else:
                self.out("  unknown command; 'help' lists them")

    # ------------------------------------------------------------------ one hand
    def play_hand(self) -> bool:
        """Play one hand. False if you quit during it (the hand is abandoned and not counted)."""
        t, P = self.t, self.P
        t.rebought = []
        t.start_hand()
        self.out("")
        for name in t.rebought:
            self.out(("You bust and rebuy" if name == self.hero else f"Seat {self.seat_of[name]} busted and rebuys")
                     + f" for {_fmt(t.stack)}")
        h = t.order.index(self.hero)
        self.out(f"Hand {self.hands + 1}: you are seat {self.seat} ({_labels(self.n)[h]}), stack {_fmt(t.stacks[h])}"
                 f", cards {_cards(t.holes[h])}")
        mine, seen, dealt = [], len(t.actions), ""
        while True:
            st = t.st
            i = st.actor_index
            bets, stacks = list(st.bets), list(st.stacks)
            state = t.game_state(self.history)
            if t.order[i] == self.hero:
                ref = P.predict(state, mode="argmax", n_reasons=0)
                d = self.ask(ref)
                self.pending = None
                if d is None:
                    self.out("  (hand abandoned)")
                    return False
                mine.append((ref, d))
            else:
                d = P.predict_batch([state], mode="sample", rng=self.rng)[0]
            rec = t.apply(d)
            new = t.actions[seen:]
            seen = len(t.actions)
            self.out(f"  {self.says(i, self.describe(i, new[0], bets, stacks))}")
            for a in new[1:]:
                p = a.split()
                if p[0] == "d":                                 # several at once on an all-in run-out
                    dealt += p[-1]
                    street = {6: "Flop", 8: "Turn", 10: "River"}.get(len(dealt), "Board")
                    pot = float(t.st.total_pot_amount)
                    self.out(f"  {street}: {_cards(dealt)}" + (f"   (pot {_fmt(pot)})" if pot and rec is None else ""))
                elif p[1] == "sm":
                    j = int(p[0][1:]) - 1
                    if len(p) > 2:
                        from pokerkit import StandardHighHand
                        made = StandardHighHand.from_game(p[2], self.board().replace(" ", "")).entry.label \
                            if len(self.board().split()) == 5 else ""
                        self.out(f"  {self.says(j, 'shows ' + _cards(p[2]))}" + (f"  ({made.lower()})" if made else ""))
                    else:
                        self.out(f"  {self.says(j, 'mucks')}")
            if rec is not None:
                break
        self.finish(rec, mine)
        return True

    def finish(self, rec: dict, mine: list) -> None:
        t = self.t
        rows = hand_rows(rec, t.site, t.stakes)
        self.history.update(pd.DataFrame(rows)[STAT_ROW_COLS] if rows else pd.DataFrame())
        for name, start, net in zip(rec["players"], rec["stacks"], rec["net"]):
            t.bank[name] = round(start + net, 2)
        h = rec["players"].index(self.hero)
        self.hands += 1
        for name, v in zip(rec["players"], rec["net"]):
            self.nets[name] = self.nets.get(name, 0.0) + v
        self.write_hand(rec)
        self.net += rec["net"][h]
        res = [f"{self.who(i).split(' (')[0]} {v:+.2f}" for i, v in enumerate(rec["net"]) if abs(v) >= 0.005]
        self.out("  result: " + ", ".join(res))
        if mine:
            self.out("  review (what typical players did in your spots):")
            review = []
            for ref, d in mine:
                key = {"f": "fold", "cc": "call" if "call" in ref.action_probs else "check",
                       "cbr": "raise" if "raise" in ref.action_probs else "bet"}[d.act]
                probs = "  ".join(f"{k} {v:.0%}" for k, v in ref.action_probs.items())
                p = ref.action_probs.get(key, 0.0)
                flag = "  <- rare" if p < RARE else ""
                self.out(f"    {ref.street:8} you {key:5} | {probs}{flag}")
                review.append({"hand": self.hands, "street": ref.street, "position": ref.position,
                               "to_call": ref.to_call, "action": key,
                               "probs": {k: round(v, 4) for k, v in ref.action_probs.items()}})
            if self.save is not None:                    # read by `cli stats` (leaks across sessions)
                with open(review_path(self.save), "a") as f:
                    f.writelines(json.dumps(r) + "\n" for r in review)

    def run(self) -> int:
        mode = "session: stacks carry over, busted players rebuy" if self.carry else "practice: stacks reset each hand"
        self.out(f"{self.n} players, {self.t.stakes} ({self.t.site}), blinds {_fmt(self.t.sb)}/{_fmt(self.bb)}, "
                 f"stacks {_fmt(self.t.stack)} ({mode}). You are seat {self.seat}. 'help' for commands.")
        while True:
            if not self.play_hand():
                break
            try:
                line = self.inp("Enter = next hand, 'session' = results, 'quit' = stop > ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if line in ("session", "stats"):
                self.summary()
                try:
                    line = self.inp("Enter = next hand, 'quit' = stop > ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    break
            if line in ("quit", "q", "exit"):
                break
        self.out("Session over:")
        self.summary(final=True)
        return 0


# ---------------------------------------------------------------------- stats over saved sessions
def session_stats(paths: list[str | Path], min_spot: int = 3) -> list[str]:
    """Your long-run numbers from saved practice / session files (.phhs, plus the .review.jsonl written next to
    them): results, VPIP / PFR / ... over all hands, results by position, and the spots where you most often did
    what typical players rarely do (by street x facing a bet or not x your action)."""
    from pokerkit import HandHistory

    from poker_player.features import hand_events

    paths = sorted({Path(p) for p in paths})
    rows, per_file, hands = [], [], []
    for path in paths:
        with open(path, "rb") as f:
            hs = [h for h in HandHistory.load_all(f) if "You" in (h.players or [])]
        net_bb = 0.0
        for k, h in enumerate(hs):
            n = len(h.players)
            me = h.players.index("You")
            bb = float(h.blinds_or_straddles[1])
            acts = [a.split("#")[0].strip() for a in h.actions]
            holes = [a.split()[3] for a in acts if a.startswith("d dh")]
            rec = {"players": list(h.players), "holes": holes, "actions": [a for a in acts if not a.startswith("d dh")],
                   "stacks": [float(v) for v in h.starting_stacks], "sb": float(h.blinds_or_straddles[0]), "bb": bb,
                   "hand_id": f"{path.name}#{k}", "table": 0, "hand_no": k}
            rows += hand_rows(rec, "PS", "100NLH")
            net = (float(h.finishing_stacks[me]) - float(h.starting_stacks[me])) / bb
            net_bb += net
            hands.append({"position": _labels(n)[me], "net_bb": net, "players": n})
        per_file.append((path.name, len(hs), net_bb))
    if not hands:
        return ["  no saved hands found (practice / session save to sessions/ by default)"]
    H = pd.DataFrame(hands)
    total, nh = H["net_bb"].sum(), len(H)
    L = [f"  {len(paths)} file(s), {nh} hands: you {total:+.1f} bb ({total / nh * 100:+.1f} bb/100)"
         + ("" if nh >= 1000 else f"; with {nh} hands bb/100 is mostly luck (it settles after thousands of hands)")]
    for name, k, v in per_file:
        L.append(f"    {name}: {k} hands, {v:+.1f} bb")
    D = pd.DataFrame(rows)
    E = hand_events(D.assign(hand_idx=pd.factorize(D["hand_id"])[0])[STAT_ROW_COLS + ["hand_idx"]]) if len(D) else None
    if E is not None and (E["player"] == "You").any():
        c = E[E["player"] == "You"][EVENT_COLS].sum()
        c["hands"] = nh                                   # every hand was dealt to you (walks have no decision)
        rate = lambda m, o: f"{c[m] / c[o]:.0%}" if c[o] else "-"            # noqa: E731
        af = f"{c['agg'] / c['calls']:.1f}" if c["calls"] else "-"
        L.append(f"  your play: VPIP {rate('vpip', 'hands')}, PFR {rate('pfr', 'hands')}, 3-bet {rate('tb', 'tb_opp')}"
                 f", limp {rate('limp', 'limp_opp')}, c-bet {rate('cb', 'cb_opp')}, fold to 3-bet {rate('f3b', 'f3b_opp')}"
                 f", AF {af}")
        mean = dict(zip(["vpip", "pfr", "limp", "threebet", "af"],
                        json.loads((Path(__file__).parent / "styles.json").read_text())["scale"]["mean"]))
        mean["af"] = float(np.exp(mean["af"]))              # the scale holds log AF
        st = {s: (c[m] / c[o] if c[o] else mean.get(s, 0.0)) for s, (m, o, _) in STAT_DEF.items()}
        L.append(f"  closest real style: {classify(st)}" + ("" if nh >= 200 else f" (from {nh} hands: a rough read; "
                 "stats with no chance yet count as average)"))
    L.append("  by position:   hands     bb   bb/100")
    from poker_player.features import POSITIONS
    order = {p: k for k, p in enumerate(POSITIONS)}
    for pos, g in sorted(H.groupby("position"), key=lambda kv: order.get(kv[0], 99)):
        L.append(f"    {pos:10} {len(g):7d} {g['net_bb'].sum():+7.1f} {g['net_bb'].mean() * 100:+8.1f}")
    reviews = [r for p in paths if review_path(p).exists() for r in map(json.loads, open(review_path(p)))]
    if not reviews:
        L.append("  no review data (files saved before this was added): leaks need new sessions")
        return L
    R = pd.DataFrame(reviews)
    R["facing"] = np.where(R["to_call"] > 0, "facing a bet", "not facing a bet")
    R["p"] = [r["probs"].get(r["action"], 0.0) for r in reviews]
    R["rare"] = R["p"] < RARE
    L.append(f"  your decisions vs typical players: {len(R)} decisions, {R['rare'].mean():.0%} were rare (< {RARE:.0%})")
    g = (R.groupby(["street", "facing", "action"], sort=False)
         .agg(n=("p", "size"), rare=("rare", "sum"), typical=("p", "mean")).reset_index())
    g = g[(g["n"] >= min_spot) & (g["rare"] > 0)].sort_values(["rare", "typical"], ascending=[False, True])
    if g.empty:
        L.append(f"  no spot where you were often rare (needs {min_spot}+ decisions of a kind)")
    else:
        L.append("  spots where you most often did what typical players rarely do:")
        for r in g.head(5).itertuples():
            L.append(f"    {r.street}, {r.facing}: you {r.action} {r.n} times, {r.rare} of them rare; typical players "
                     f"{r.action} {r.typical:.0%} of the time there on average")
    return L
