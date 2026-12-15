"""Bot-vs-bot cash-game simulator (task 10.1): model players at real tables, hands played to the end.

    from poker_player.sim import simulate
    for hand in simulate(Predictor(), site="PS", stakes="100NLH", n_players=6, hands=1000, tables=32, seed=0): ...

Each table seats its own model players (identities are per table, so their histories stay separate). Every hand:
stacks reset to `stack_bb` big blinds (a cash game with auto top-up), the button moves one seat, a shuffled deck deals
real hole cards, and the acting player's decision is drawn (mode "sample") from Predictor with its own hole cards, so the
card models (traj_v9_sizes) choose actions and sizes on every street. pokerkit plays the hand out (board, all-in
run-outs, showdown, pot). After each hand, the players' tendency stats (VPIP, PFR, ... and the sizing stats) are
updated from that hand with the training pipeline's own code (replay_hand -> hand_events / size_events), shrunk toward
the site x stakes population exactly as in training, and passed to the model on their next hands. Without profiles,
players start with no history (hands_seen 0), as new players do in the data, and stay for the whole run.

With profiles (Profiles, from scripts/build_profiles.py; task 10.2), every seat is taken by a real player's profile:
a real session of a real player is drawn (uniformly over sessions, so a player's seat time ~ their real hands): the
player's history is seeded with their real event counts times u = their hands before that session / their total
hands (their stats at that moment, hands_seen included), and they leave after the session's real length, when the
next session takes the seat. (Without sessions.parquet: a profile ~ its hands, u ~ U(0, 1), a length from all
sessions.) The table is then a real mix of player types.
With real_stacks, each hand a profile's stack is drawn from that player's own real starting stacks (so short-stackers
stay short and the table's stack mix is the real one) instead of the fixed `stack_bb`.

All tables advance together: every step, each table with a player to act contributes one state to one
Predictor.predict_batch call (~3 ms per decision instead of ~30 ms one at a time).

table_stats(decision rows) computes the comparison metrics; the same function is used for simulated and real hands.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from poker_player.features import EVENT_COLS, STAT_DEF, hand_events, population_rates
from poker_player.predict import _dec
from poker_player.replay import position_labels, replay_hand
from poker_player.sizing import SIZE_EVENT_COLS, SIZE_STAT_DEF, size_events, size_population

RANKS, SUITS = "23456789TJQKA", "cdhs"
DECK = [r + s for r in RANKS for s in SUITS]
SEAT_COUNT_SITES = {"PS", "FTP"}                 # the only sites whose data records the table size
STAT_ROW_COLS = ["hand_id", "player", "position", "street", "action", "raises_this_street", "to_call_bb",
                 "is_preflop_aggressor", "amount_to_bb", "put_in_bb", "pot_bb", "is_allin"]


def stakes_big_blind(stakes: str) -> float:
    """'100NLH' -> 1.0 (the big blind in dollars, as in the data: 100NL = $0.50/$1)."""
    return int(stakes.removesuffix("NLH")) / 100


def stakes_small_blind(stakes: str) -> float:
    """The small blind in dollars as in the data: half the big blind, except 25NL ($0.10/$0.25 on every site)."""
    return 0.10 if stakes == "25NLH" else stakes_big_blind(stakes) / 2


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


class History:
    """Running event counts per player -> PlayerStats dicts (earlier hands only, shrunk to the population)."""

    def __init__(self, pop: dict):
        self.pop = pop
        self.ev: dict[str, np.ndarray] = {}
        self.sz: dict[str, np.ndarray] = {}

    def stats(self, name: str) -> dict:
        e = self.ev.get(name, np.zeros(len(EVENT_COLS)))
        z = self.sz.get(name, np.zeros(len(SIZE_EVENT_COLS)))
        E, Z = dict(zip(EVENT_COLS, e)), dict(zip(SIZE_EVENT_COLS, z))
        out = {s: float((E[m] + k * self.pop[s]) / (E[o] + k)) for s, (m, o, k) in STAT_DEF.items()}
        out.update({s: float((Z[a] + k * self.pop[s]) / (Z[n] + k)) for s, (a, n, k) in SIZE_STAT_DEF.items()})
        out.update(hands_seen=float(E["hands"]), opens_seen=float(Z["n_open"]), bets_seen=float(Z["n_bet"]))
        return out

    def seed(self, name: str, ev: np.ndarray, sz: np.ndarray) -> None:
        """Start a player with earlier (real) event counts."""
        self.ev[name], self.sz[name] = np.array(ev, float), np.array(sz, float)

    def update(self, dec: pd.DataFrame) -> None:
        """Add finished hands' decision rows (STAT_ROW_COLS) to the counts."""
        if dec.empty:
            return
        d = dec.assign(hand_idx=pd.factorize(dec["hand_id"])[0])
        for table, cols, ev in ((self.ev, EVENT_COLS, hand_events(d)), (self.sz, SIZE_EVENT_COLS, size_events(d))):
            if ev.empty:
                continue
            g = ev.groupby("player")[cols].sum()
            for name, row in zip(g.index, g.to_numpy(float)):
                table[name] = table.get(name, np.zeros(len(cols))) + row


class Profiles:
    """Real players' summed event counts (profiles.parquet) and session lengths (sessions.npy)."""

    def __init__(self, path: str | Path):
        path = Path(path)
        df = pd.read_parquet(path / "profiles.parquet")
        df = df[df["weight"] > 0].reset_index(drop=True)
        self.player = df["player"].to_numpy()
        self.ev = df[EVENT_COLS].to_numpy(float)
        self.sz = df[SIZE_EVENT_COLS].to_numpy(float)
        self.p = df["weight"].to_numpy(float) / df["weight"].sum()
        self.sessions = np.load(path / "sessions.npy")
        self.sess = None                                   # real sessions: (profile index, u, length)
        if (path / "sessions.parquet").exists():
            ss = pd.read_parquet(path / "sessions.parquet")
            index = {p: k for k, p in enumerate(self.player)}
            j = ss["player"].map(index)
            ss = ss[j.notna()]
            self.sess = (j[j.notna()].to_numpy(int), ss["start_seen"].to_numpy(float),
                         ss["total"].clip(lower=1).to_numpy(float), ss["length"].to_numpy(int))
        self.stacks: list[np.ndarray] = []
        if (path / "stacks.parquet").exists():           # each player's real starting stacks (bb) at such tables
            st = pd.read_parquet(path / "stacks.parquet")
            pooled = st["stack_bb"].to_numpy(float)
            by = {k: v.to_numpy(float) for k, v in st.groupby("player")["stack_bb"]}
            self.stacks = [by.get(name, pooled) for name in self.player]

    @classmethod
    def from_styles(cls, styles: list[str], site: str, stakes: str, hands: int = 1000) -> Profiles:
        """One profile per real-data style (poker_player.styles): its per-hand counts x `hands` as whole counts.
        Seat them with Table(seat_profiles=...): the seat keeps its style for the whole run (stats still update)."""
        from poker_player.styles import per_hand

        self = cls.__new__(cls)
        uniq = list(dict.fromkeys(styles))
        self.player = np.array(uniq)
        self.ev = np.array([[round(per_hand(n, site, stakes)[c] * hands) for c in EVENT_COLS] for n in uniq], float)
        self.sz = np.array([[per_hand(n, site, stakes)[c] * hands for c in SIZE_EVENT_COLS] for n in uniq], float)
        for c in ("n_open", "n_open_min", "n_rr", "n_bet", "n_praise", "n_aggr", "n_allin"):   # counts are whole
            k = SIZE_EVENT_COLS.index(c)
            self.sz[:, k] = np.round(self.sz[:, k])
        self.p = np.full(len(uniq), 1 / len(uniq))
        self.sessions, self.sess, self.stacks = np.array([10 ** 9]), None, []
        return self

    def history(self, j: int, u: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Event counts of a random share u of profile j's real hands: whole counts, as a real player's earlier hands
        are. (Scaling the month's counts by u instead gave fractional counts that carry the player's long-run rates
        from the first hand: the model, trained on noisy early stats, then played those players more extreme.)
        Per-hand opportunities and made counts are drawn without replacement (hypergeometric), per-decision counts
        (AF's bets/calls, the sizing counts) binomially; sums of sizes keep the player's mean."""
        ev, sz = self.ev[j], self.sz[j]
        E, Z = dict(zip(EVENT_COLS, ev.astype(np.int64))), dict(zip(SIZE_EVENT_COLS, sz))
        hands = int(E["hands"])
        h = int(rng.binomial(hands, u)) if hands else 0
        f = h / hands if hands else 0.0

        def sub(good, total, n):           # how many of `good` (out of `total`) fall in a random sample of n
            good, total, n = int(good), int(total), int(n)
            return int(rng.hypergeometric(good, total - good, n)) if total > 0 and n > 0 and good > 0 else 0

        out = {"hands": h}
        for made in ("vpip", "pfr"):
            out[made] = sub(E[made], hands, h)
        for opp, made in (("limp_opp", "limp"), ("tb_opp", "tb"), ("f3b_opp", "f3b"), ("cb_opp", "cb")):
            out[opp] = sub(E[opp], hands, h)
            out[made] = sub(E[made], E[opp], out[opp])
        for c in ("agg", "calls"):
            out[c] = int(rng.binomial(int(E[c]), f))
        zo = {}
        for n_col, made_col, sum_col in (("n_open", "n_open_min", "s_open"), ("n_rr", None, "s_rr"),
                                         ("n_bet", None, "s_bet"), ("n_praise", None, "s_praise"),
                                         ("n_aggr", "n_allin", None)):
            n0 = int(round(Z[n_col]))
            n1 = int(rng.binomial(n0, f))
            zo[n_col] = n1
            if made_col:
                zo[made_col] = sub(round(Z[made_col]), n0, n1)
            if sum_col:
                zo[sum_col] = Z[sum_col] * n1 / n0 if n0 else 0.0
        return (np.array([out[c] for c in EVENT_COLS], float), np.array([zo[c] for c in SIZE_EVENT_COLS], float))

    def stack_bb(self, j: int, rng: np.random.Generator) -> float:
        """A starting stack (bb) of profile j, from that player's real stacks."""
        return float(rng.choice(self.stacks[j]))

    def draw(self, rng: np.random.Generator, first: bool = False) -> tuple[int, float, int]:
        """(profile index, fraction u of their history already played, session length in hands). With
        sessions.parquet: one real session, drawn uniformly (so each player's seat time ~ their real hands); else a
        profile ~ weight, u ~ U(0, 1) and a length from all sessions (older profiles, or iPoker without tables).
        first: the session in progress when the table starts, drawn ~ its length and joined at a random hand, so the
        table is in its steady state from the first hand (fresh sessions there would over-weight short ones)."""
        if self.sess is not None:
            j, start, total, length = self.sess
            if first:
                if not hasattr(self, "_len_p"):
                    self._len_p = length / length.sum()
                k = int(rng.choice(len(j), p=self._len_p))
                o = int(rng.integers(length[k]))
            else:
                k, o = int(rng.integers(len(j))), 0
            return int(j[k]), float(min((start[k] + o) / total[k], 1.0)), int(length[k] - o)
        return int(rng.choice(len(self.p), p=self.p)), float(rng.random()), int(rng.choice(self.sessions))


class Table:
    def __init__(self, tid: int, n: int, site: str, stakes: str, stack_bb: float, rng: np.random.Generator,
                 history: History | None = None, profiles: Profiles | None = None, real_stacks: bool = False,
                 seat_profiles: list[int] | None = None):
        self.tid, self.n, self.site, self.stakes, self.rng = tid, n, site, stakes, rng
        self.bb = stakes_big_blind(stakes)
        self.sb = stakes_small_blind(stakes)
        self.stack = stack_bb * self.bb
        self.history, self.profiles = history, profiles
        if real_stacks and not (profiles is not None and profiles.stacks):
            raise ValueError("real_stacks needs profiles with stacks.parquet (scripts/build_profiles.py)")
        self.real_stacks = real_stacks
        self.names = [f"t{tid}p{k}" for k in range(n)]
        self.profile = [-1] * n            # profile index per seat (-1: no profile)
        self.left = [10 ** 9] * n          # hands left in the seat's session
        self.joined = 0
        self.seat_profiles = seat_profiles            # fixed profile per seat (styles), never leaves
        if profiles is not None:
            for k in range(n):
                self._seat(k, first=True)
        self.button = int(rng.integers(n))
        self.hand_no = 0
        self.mismatches = 0
        self.st = None

    def _seat(self, k: int, first: bool = False) -> None:
        """A new real-player profile takes seat k (first: the session in progress when the table starts)."""
        if self.seat_profiles is not None:
            j, u, length = self.seat_profiles[k], 1.0, 10 ** 9
            if j is None:                                   # a seat with no history (e.g. the human in practice)
                self.joined += 1
                self.names[k] = f"t{self.tid}j{self.joined}"
                self.profile[k], self.left[k] = -1, length
                return
        else:
            j, u, length = self.profiles.draw(self.rng, first)
        self.joined += 1
        self.names[k] = f"t{self.tid}j{self.joined}"
        self.profile[k], self.left[k] = j, length
        self.history.seed(self.names[k], *self.profiles.history(j, u, self.rng))

    def start_hand(self) -> None:
        from pokerkit import Automation, NoLimitTexasHoldem

        n = self.n
        if self.profiles is not None and self.hand_no > 0:
            for k in range(n):
                self.left[k] -= 1
                if self.left[k] <= 0:
                    self._seat(k)
        self.button = (self.button + 1) % n
        seats = [(self.button + 1 + k) % n for k in range(n)]                    # PHH order: SB first, button last
        self.order = [self.names[k] for k in seats]
        self.order_profile = [self.profile[k] for k in seats]
        self.stacks = self.hand_stacks()
        deck = [DECK[j] for j in self.rng.permutation(52)]
        self.holes = [deck[2 * k] + deck[2 * k + 1] for k in range(n)]
        self.deck = deck[2 * n:]
        self.actions: list[str] = []
        self.st = NoLimitTexasHoldem.create_state(
            (Automation.ANTE_POSTING, Automation.BET_COLLECTION, Automation.BLIND_OR_STRADDLE_POSTING,
             Automation.CARD_BURNING, Automation.HOLE_CARDS_SHOWING_OR_MUCKING, Automation.HAND_KILLING,
             Automation.CHIPS_PUSHING, Automation.CHIPS_PULLING),
            True, 0, [_dec(self.sb), _dec(self.bb)] + [0] * (n - 2), _dec(self.bb), [_dec(v) for v in self.stacks], n)
        for h in self.holes:
            self.st.deal_hole(h)
        self._ops = len(self.st.operations)
        self.hand_no += 1

    def hand_stacks(self) -> list[float]:
        """Starting stacks of this hand, PHH order (subclasses can carry stacks over between hands)."""
        if self.real_stacks:   # whole cents, at least one big blind
            return [max(round(self.profiles.stack_bb(j, self.rng) * self.bb, 2), self.bb) for j in self.order_profile]
        return [self.stack] * self.n

    def game_state(self, history: History):
        from poker_player.predict import GameState

        i = self.st.actor_index
        return GameState(site=self.site, stakes=self.stakes, big_blind=self.bb, small_blind=self.sb,
                         players=[{"stack": v, "stats": history.stats(p)} for p, v in zip(self.order, self.stacks)],
                         actions=list(self.actions), hero_cards=self.holes[i],
                         seat_count=self.n if self.site in SEAT_COUNT_SITES else None)

    def _log_showdown(self) -> None:
        """Add pokerkit's automatic show / muck operations as PHH actions ('pN sm AhKd' shows, 'pN sm' mucks)."""
        from pokerkit import HoleCardsShowingOrMucking

        for op in self.st.operations[self._ops:]:
            if isinstance(op, HoleCardsShowingOrMucking):
                cards = "".join(f"{c.rank}{c.suit}" for c in op.hole_cards)
                self.actions.append(f"p{op.player_index + 1} sm {cards}".rstrip())
        self._ops = len(self.st.operations)

    def apply(self, d) -> dict | None:
        """Play the decision; deal boards as needed. Returns the finished hand's record, else None."""
        st, i = self.st, self.st.actor_index
        if d.action == "fold":
            st.fold()
            self.actions.append(f"p{i + 1} f")
        elif d.action in ("check", "call"):
            st.check_or_call()
            self.actions.append(f"p{i + 1} cc")
        elif not st.can_complete_bet_or_raise_to():  # should not happen (the API replays the same actions): count it
            self.mismatches += 1
            st.check_or_call()
            self.actions.append(f"p{i + 1} cc")
        else:
            lo = float(st.min_completion_betting_or_raising_to_amount)
            hi = float(st.max_completion_betting_or_raising_to_amount)
            amt = _fmt(min(max(float(d.amount), lo), hi))   # apply exactly what is written down
            st.complete_bet_or_raise_to(Decimal(amt))
            self.actions.append(f"p{i + 1} cbr {amt}")
        self._log_showdown()
        while st.status and st.can_deal_board():
            k = 3 if not st.board_cards else 1
            cards, self.deck = "".join(self.deck[:k]), self.deck[k:]
            st.deal_board(cards)
            self.actions.append(f"d db {cards}")
            self._log_showdown()
        if st.status:
            return None
        return {"table": self.tid, "hand_no": self.hand_no, "hand_id": f"t{self.tid}-{self.hand_no}",
                "players": list(self.order), "profiles": list(self.order_profile), "holes": list(self.holes), "actions": list(self.actions),
                "stacks": list(self.stacks), "bb": self.bb, "sb": self.sb, "mismatches": self.mismatches,
                "net": [float(s) - v for s, v in zip(st.stacks, self.stacks)]}


def hand_rows(hand: dict, site: str, stakes: str) -> list[dict]:
    """Decision rows of a finished hand, from the training pipeline's replay (columns as decisions_v2)."""
    n = len(hand["players"])
    acts = [f"d dh p{k + 1} {h}" for k, h in enumerate(hand["holes"])] + hand["actions"]
    rows = replay_hand(acts, list(hand["stacks"]), [hand["sb"], hand["bb"]] + [0] * (n - 2), [0] * n,
                       players=hand["players"], hand_id=hand["hand_id"])
    for r in rows:
        r.update(site=site, stakes=stakes, table=hand["table"], hand_no=hand["hand_no"])
    return rows


def phh(hand: dict, site: str, stakes: str, k: int) -> str:
    """One hand in the data's .phhs format (hole cards shown)."""
    n = len(hand["players"])
    acts = [f"d dh p{j + 1} {h}" for j, h in enumerate(hand["holes"])] + hand["actions"]
    blinds = [_fmt(hand["sb"]), _fmt(hand["bb"])] + ["0"] * (n - 2)
    fin = [_fmt(s + v) for s, v in zip(hand["stacks"], hand["net"])]
    return "\n".join([
        f"[{k}]", "variant = 'NT'", "ante_trimming_status = false", f"antes = [{', '.join(['0'] * n)}]",
        f"blinds_or_straddles = [{', '.join(blinds)}]", f"min_bet = {_fmt(hand['bb'])}",
        f"starting_stacks = [{', '.join(_fmt(v) for v in hand['stacks'])}]", f"actions = {acts!r}",
        f"venue = 'simulated ({site} {stakes} model players)'", f"hand = {k}", f"seat_count = {n}",
        f"table = 't{hand['table']}'", f"players = {hand['players']!r}", f"finishing_stacks = [{', '.join(fin)}]", ""])


def simulate(P, site: str, stakes: str, n_players: int = 6, hands: int = 1000, tables: int = 32,
             stack_bb: float = 100, seed: int = 0, pop: dict | None = None, profiles: Profiles | None = None,
             real_stacks: bool = False, on_step=None,
             seat_profiles: list[int] | None = None) -> Iterator[tuple[dict, list[dict]]]:
    """Yield (hand record, decision rows) for `hands` hands in total, spread over `tables` tables."""
    warnings.filterwarnings("ignore", message="A card being dealt", category=UserWarning)
    rng = np.random.default_rng(seed)
    if pop is None:
        pop = P.population["by_site_stakes"].get(f"{site}|{stakes}", P.population["overall_median"])
    history = History(pop)
    per = [hands // tables + (t < hands % tables) for t in range(tables)]
    T = [Table(t, n_players, site, stakes, stack_bb, np.random.default_rng([seed, t]), history, profiles,
               real_stacks, seat_profiles)
         for t in range(tables)]
    live = [t for t, k in zip(T, per) if k > 0]
    for t in live:
        t.start_hand()
    left = {t.tid: k for t, k in zip(T, per)}
    while live:
        states = [t.game_state(history) for t in live]
        decisions = P.predict_batch(states, mode="sample", rng=rng)
        done, rows = [], []
        for t, d in zip(live, decisions):
            h = t.apply(d)
            if h is not None:
                r = hand_rows(h, site, stakes)
                done.append((h, r))
                rows += r
        history.update(pd.DataFrame(rows, columns=None)[STAT_ROW_COLS] if rows else pd.DataFrame())
        for h, r in done:
            left[h["table"]] -= 1
            yield h, r
        live = [t for t in live if left[t.tid] > 0 or t.st.status]
        for t in live:
            if not t.st.status:
                t.start_hand()
        if on_step:
            on_step(len(states))


# ------------------------------------------------------------------ comparison metrics
def table_stats(dec: pd.DataFrame, min_hands: int = 200) -> dict:
    """Metrics of a set of hands from their decision rows (sim or real, same code). dec needs STAT_ROW_COLS.

    Pooled tendency stats (made / opportunities over all player-hands, as features.population_rates), sizing
    stats (sizing.size_population), action shares by street x facing a bet, how far hands go, and the spread of
    per-player VPIP / PFR / AF over players with >= min_hands hands."""
    d = dec[STAT_ROW_COLS].reset_index(drop=True).copy()
    d["hand_idx"] = pd.factorize(d["hand_id"])[0]
    ev = hand_events(d)
    out: dict = {"hands": int(d["hand_idx"].nunique()), "decisions": len(d)}
    out["stats"] = population_rates(ev)
    out["sizing"] = size_population(size_events(d))

    act = d["action"].astype(str)
    cls = np.select([act == "fold", act.isin(["check", "call"])], ["fold", "check/call"], "bet/raise")
    facing = np.where(d["to_call_bb"].to_numpy() > 0, "facing a bet", "not facing")
    shares = (pd.crosstab([d["street"].astype(str), facing], cls, normalize="index"))
    out["actions"] = {f"{s}, {f}": row.to_dict() for (s, f), row in shares.iterrows()}

    # how far hands go: a player saw the flop if they did not fold preflop and the hand went past preflop
    folded = d[act == "fold"].groupby(["hand_idx", "player"])["street"].first().astype(str)
    ph = d.groupby(["hand_idx", "player"]).size().rename("n").reset_index()
    ph["fold_street"] = folded.reindex(pd.MultiIndex.from_frame(ph[["hand_idx", "player"]])).to_numpy()
    in_at_end = ph["fold_street"].isna()
    n_end = in_at_end.groupby(ph["hand_idx"]).transform("sum")
    showdown = n_end >= 2
    postflop = d[d["street"].astype(str) != "preflop"].groupby("hand_idx").size()
    past_pre = ph["hand_idx"].map(postflop).notna() | showdown
    saw_flop = past_pre & (ph["fold_street"] != "preflop")
    hand_sd = showdown.groupby(ph["hand_idx"]).first()
    out["flow"] = {
        "decisions per hand": len(d) / max(out["hands"], 1),
        "hands reaching the flop": float(past_pre.groupby(ph["hand_idx"]).first().mean()),
        "hands reaching showdown": float(hand_sd.mean()),
        "saw flop (per player-hand)": float(saw_flop.mean()),
        "WTSD (showdown | saw flop)": float((saw_flop & showdown & in_at_end).sum() / max(saw_flop.sum(), 1)),
        "all-in share of bets/raises": float(d.loc[act.isin(["bet", "raise"]), "is_allin"].mean()),
    }
    per = ev.groupby("player")[EVENT_COLS].sum()
    per = per[per["hands"] >= min_hands]
    spread = {}
    for name, (m, o) in {"VPIP": ("vpip", "hands"), "PFR": ("pfr", "hands"), "AF": ("agg", "calls")}.items():
        v = (per[m] / per[o].replace(0, np.nan)).dropna()
        spread[name] = {"players": len(v), **({f"p{q}": float(np.percentile(v, q)) for q in (10, 50, 90)} if len(v)
                                               else {})}
    out["player spread"] = spread
    return out


def win_rates(hands: list[dict]) -> pd.DataFrame:
    """bb/100 by position (PHH order positions) from hand records."""
    recs = []
    for h in hands:
        n = len(h["players"])
        labels = position_labels(n) if n > 2 else ["BB", "BTN/SB"]        # PHH heads-up: p1 is the big blind
        for k, v in enumerate(h["net"]):
            recs.append((labels[k], v / h["bb"]))
    df = pd.DataFrame(recs, columns=["position", "bb"])
    g = df.groupby("position", sort=False)["bb"]
    return pd.DataFrame({"hands": g.size(), "bb/100": 100 * g.mean(), "se": 100 * g.std() / np.sqrt(g.size())})
