"""Inference API (tasks 8.1, 8.2): what would a 2009 online cash-game player do here?

    from poker_player.predict import GameState, Predictor
    state = GameState(stakes="100NLH", big_blind=1, small_blind=0.5,
                      players=[{"stack": 100}, {"stack": 100}, {"stack": 100}],
                      actions=["p3 cbr 3"], hero_cards="AhKd")          # p1 (SB) to act
    d = Predictor().predict(state, mode="sample")
    d.action, d.amount, d.action_probs, d.sizes, d.reasons

GameState follows PHH (the training data's format):
  * players in PHH order: small blind first, button last. HEADS-UP: p1 posts the BIG blind and p2 is the
    button/small blind (PHH lists blinds reversed for 2 players; see CLAUDE.md).
  * actions: "pN f" fold, "pN cc" check/call, "pN cbr X" bet/raise TO X chips this street, "d db Cards" board.
    Hole-card deals ("d dh ...") are optional and added automatically; hero_cards gives the acting player's cards.
  * Amounts in chips; big_blind sets the unit. site/stakes pick the player pool (behaviour differs a lot).
  * Player stats (VPIP etc.) are optional; missing ones use the site x stakes population value, which is what
    the model saw for players with no history. The model was trained on stats shrunk toward the population
    (stat = (made + K * pop) / (opportunities + K)), so pass shrunk values for small samples.
  * iPoker (site "IPN") only: a stack may be None (unknown, as in the iPoker data). The models never use iPoker
    stacks, so probabilities are unchanged; the all-in size then has raise_to None and legal max_raise_to is None.
The state is replayed with pokerkit: illegal actions, acting out of turn, or a state where nobody is to act raise
ValueError.

Models: action = models/seq_B2 (no cards: neural main model over the flat features + the action sequence, test log
loss 0.1% below the LightGBM models/main; main_net=None uses models/main) or, with hero_cards, a whole-hand latent-card policy trained on all six sites
(showdown-outcome model for PS/FTP/IPN, where losers' cards are often hidden) with the main model as a fixed offset and
preflop + river fold-monotonicity penalties: models/traj_v9_sizes on every street
(traj / traj_preflop can point preflop at a different model); fallback policy_v4 + premium rule preflop if traj is
unavailable).
Size = models/sizing_v2 or, with hero_cards, the card model's size head (traj_v9_sizes: P(size | hole cards, x) with
sizing_v2 as a fixed offset, trained inside the hidden-card likelihood). With a card model without a size head:
preflop models/sizing_cards_v1 (CardSizer), postflop models/sizing_cards_post_v1 (PostCardSizer). reasons = the LightGBM main model's top feature
contributions (SHAP) for the chosen action: they explain the public-information part only (approximately, for the neural
model's probabilities).
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from functools import cached_property
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from poker_player.features import (PLAYER_STATS, SITES, STAKES, build_features)
from poker_player.models import (ROOT, CardSizer, MainModel, Policy, PostCardSizer, SeqMainModel, SizeModel,
                                 TrajModel)
from poker_player.replay import replay_hand
from poker_player.sizing import (ALLIN, BET_EDGES, CONTEXTS, POST_BET, PRE_EDGES, PREFLOP, RAISE_EDGES,
                                  SIZE_CLASSES, context)

CARD = r"[2-9TJQKA][cdhs]"
SIZE_STATS = ["open_mult", "open_min_rate", "reraise_mult", "bet_frac", "postflop_raise_mult", "allin_rate"]
# representative size per bucket: preflop / postflop raise = multiple of the bet level faced, bet = pot fraction
# fixed amount per bucket, used only without models/size_within_v1 (real within-bucket sizes; see _within_value)
PRE_MULT = [None, 2.5, 3.0, 3.5, 4.0, 5.0]          # None = minimum legal raise
BET_FRAC = [0.33, 0.5, 0.7, 1.0, 1.5]
RAISE_MULT = [None, 2.5, 4.0]


class PlayerStats(BaseModel):
    """Tendencies from the player's EARLIER hands (fractions, AF = postflop (bets + raises) / calls)."""
    vpip: float | None = Field(None, ge=0, le=1)
    pfr: float | None = Field(None, ge=0, le=1)
    threebet: float | None = Field(None, ge=0, le=1)
    limp: float | None = Field(None, ge=0, le=1)
    fold_to_3bet: float | None = Field(None, ge=0, le=1)
    cbet: float | None = Field(None, ge=0, le=1)
    af: float | None = Field(None, ge=0)
    hands_seen: float = Field(0, ge=0)
    # sizing (only used for the acting player)
    open_mult: float | None = Field(None, ge=1)          # usual open, x the bet faced
    open_min_rate: float | None = Field(None, ge=0, le=1)
    reraise_mult: float | None = Field(None, ge=1)
    bet_frac: float | None = Field(None, ge=0)            # usual postflop bet, fraction of the pot
    postflop_raise_mult: float | None = Field(None, ge=1)
    allin_rate: float | None = Field(None, ge=0, le=1)
    opens_seen: float = Field(0, ge=0)
    bets_seen: float = Field(0, ge=0)


class Player(BaseModel):
    name: str | None = None
    stack: float | None = Field(None, gt=0, description="starting stack in chips; None = unknown (iPoker only)")
    stats: PlayerStats | None = None


class GameState(BaseModel):
    site: Literal[tuple(SITES)] = "PS"
    stakes: Literal[tuple(STAKES)]
    big_blind: float = Field(gt=0)
    small_blind: float = Field(gt=0)
    ante: float = Field(0, ge=0)
    players: list[Player] = Field(min_length=2, max_length=10)
    actions: list[str] = []
    hero_cards: str | None = Field(None, description="acting player's hole cards, e.g. 'AhKd'")
    seat_count: int | None = Field(None, ge=2, le=10, description="table size (6-max, 9-max...) if known")

    @field_validator("hero_cards")
    @classmethod
    def _cards(cls, v):
        if v is not None and (not re.fullmatch(f"({CARD}){{2}}", v) or v[:2] == v[2:]):
            raise ValueError(f"hero_cards must be two different cards like 'AhKd', got {v!r}")
        return v

    @field_validator("actions")
    @classmethod
    def _actions(cls, v):
        pat = re.compile(rf"^(p\d+ (f|cc|cbr \d+(\.\d+)?)|d db ({CARD}){{1,3}}|d dh p\d+ (\?\?\?\?|({CARD}){{2}}))$")
        for a in v:
            if not pat.match(a.split("#")[0].strip()):
                raise ValueError(f"bad action {a!r}: use 'pN f', 'pN cc', 'pN cbr X', 'd db Cards' or 'd dh pN Cards'")
        return v

    @model_validator(mode="after")
    def _blinds(self):
        if self.small_blind > self.big_blind:
            raise ValueError("small_blind > big_blind")
        if self.site != "IPN" and any(p.stack is None for p in self.players):
            raise ValueError("every player needs a stack; only iPoker (site 'IPN') allows unknown stacks, because the "
                             "models were trained without iPoker stacks")
        return self


class Decision(BaseModel):
    player: int                                   # 1-based PHH seat of the acting player
    position: str
    street: str
    to_call: float
    action: Literal["fold", "check", "call", "bet", "raise"]
    amount: float | None                          # bet/raise TO this many chips (call: chips put in); None = all-in with an unknown stack
    size_bucket: str | None
    action_probs: dict[str, float]
    sizes: list[dict]                             # bucket, probability, representative raise-to amount (all-in: None if the stack is unknown)
    legal: dict
    used_cards: bool
    models: dict[str, str]
    reasons: list[dict]


UNKNOWN_STACK = 1e9     # replay stand-in for an unknown stack (training replayed iPoker with inf; features NaN them)


def _dec(v) -> Decimal:
    """Exact chip amount for pokerkit. Floats drift (in the simulator's table an all-in for 31.55 left 3.6e-15
    behind and the player stayed in the betting); Decimals of the written amounts add up exactly, so the API and the
    simulator's table always agree on who is to act."""
    return Decimal(repr(float(v)))


def _stacks(s: "GameState") -> list[float]:
    return [UNKNOWN_STACK * s.big_blind if p.stack is None else p.stack for p in s.players]


def _bucket_of(k: int, to: float, level: float, pot: float, put_in: float) -> int:
    """Size bucket of raise-to amount `to` in bucket k's context (same edges as sizing.size_bucket)."""
    if k < len(PREFLOP):
        return int(np.searchsorted(PRE_EDGES, to / level, side="right")) if level > 0 else -1
    if k < len(PREFLOP) + len(POST_BET):
        return len(PREFLOP) + int(np.searchsorted(BET_EDGES, (to - put_in) / pot, side="right")) if pot > 0 else -1
    return len(PREFLOP) + len(POST_BET) + int(np.searchsorted(RAISE_EDGES, to / level, side="right")) \
        if level > 0 else -1


class Predictor:
    def __init__(self, main="models/main", main_net="models/seq_B2", policy="models/policy_v4",
                 sizing="models/sizing_v2", card_sizing="models/sizing_cards_v1",
                 post_card_sizing="models/sizing_cards_post_v1",
                 traj="models/traj_v9_sizes", traj_preflop="models/traj_v9_sizes",
                 population="models/population_v1.json", size_within="models/size_within_v1",
                 size_rounding="poker_player/size_rounding.json", device=None):
        """main_net: neural main model for actions without hero_cards (None or missing files: LightGBM main; the
        LightGBM main model is still the card models' offset and gives the reasons).
        traj / traj_preflop: whole-hand latent-card policies used for actions with hero_cards postflop / preflop;
        None (or missing files) falls back to policy (preflop, + premium rule) and the main model postflop.
        size_within: real sizes inside each size bucket (scripts/build_size_within.py): the raise-to amount of the
        chosen bucket is a real size drawn from it in mode='sample', its median in mode='argmax' and in `sizes`
        (None or missing: one fixed size per bucket, PRE_MULT / BET_FRAC / RAISE_MULT).
        size_rounding: how round real amounts are (scripts/build_size_rounding.py): in mode='sample' a drawn amount is
        snapped to a 5 / 1 / 0.5 / 0.1 bb grid with the real shares for the site, street type and amount, if it stays
        legal and in the same bucket (None: amounts as drawn)."""
        self.paths = {"main": main, "main_net": main_net, "policy": policy, "sizing": sizing, "card_sizing": card_sizing,
                      "post_card_sizing": post_card_sizing, "traj": traj, "traj_preflop": traj_preflop,
                      "size_within": size_within, "size_rounding": size_rounding}
        self._trajs = {}
        self.device = device
        self.population = json.loads((ROOT / population).read_text())
        self.size_model = SizeModel(sizing)
        self.columns = self.size_model.columns          # features_v4 (70) + 8 hero sizing columns
        self.categories = self.size_model.meta["categories"]

    @cached_property
    def within(self) -> dict | None:
        p = self.paths["size_within"]
        f = ROOT / p / "quantiles.json" if p else None
        return json.loads(f.read_text())["table"] if f and f.exists() else None

    @cached_property
    def rounding(self) -> dict | None:
        p = self.paths["size_rounding"]
        f = ROOT / p if p else None
        return json.loads(f.read_text()) if f and f.exists() else None

    def _round_amount(self, k, amount, level, pot, put_in, lo, hi, bb, site, preflop, rng) -> float:
        """Snap a sampled raise-to amount (chips) to a grid drawn with real players' shares (5 / 1 / 0.5 / 0.1 bb or
        none). Only if the result stays legal (lo..hi, short of all-in unless it was) and in bucket k; else the next
        finer grid; else the amount as drawn."""
        R = self.rounding
        if R is None or bb <= 0:
            return amount
        hi = float("inf") if hi is None else hi            # unknown stack (iPoker)
        kind = "preflop" if preflop else "postflop"
        band = str(int(np.searchsorted(R["bands"], amount / bb, side="left")))
        share = None
        for key in (site, "all"):
            share = R["share"].get(key, {}).get(kind, {}).get(band)
            if share:
                break
        if not share:
            return amount
        j = int(rng.choice(len(share), p=np.asarray(share) / sum(share)))
        for step in R["steps"][j:]:
            to = float(round(round(amount / bb / step) * step * bb, 2))
            if lo - 1e-9 <= to <= hi + 1e-9 and (to < hi - 1e-9 or amount >= hi - 1e-9) \
                    and _bucket_of(k, to, level, pot, put_in) == k:
                return to
        return amount

    def _within_value(self, k: int, site: str, street: str, rng: np.random.Generator | None) -> float | None:
        """A real within-bucket size for bucket k (multiple of the bet faced, or share of the pot for postflop
        bets): drawn with rng, the median without. None: no table entry (min / all-in buckets, or no table)."""
        if self.within is None:
            return None
        cls, sg = SIZE_CLASSES[k], "preflop" if street == "preflop" else "postflop"
        for site_key, st in ((site, street), ("all", street), (site, sg), ("all", sg)):
            vals = self.within.get(site_key, {}).get(cls, {}).get(st)
            if vals:
                return float(vals[int(rng.integers(len(vals)))] if rng is not None else vals[len(vals) // 2])
        return None

    @cached_property
    def main(self) -> MainModel:
        return MainModel(self.paths["main"])

    @cached_property
    def main_net(self) -> SeqMainModel | None:
        p = self.paths["main_net"]
        return SeqMainModel(p, device=self.device) if p and (ROOT / p / "model.pt").exists() else None

    def _traj(self, key: str) -> TrajModel | None:
        p = self.paths[key]
        if p not in self._trajs:
            self._trajs[p] = TrajModel(p, main=self.main) if p and (ROOT / p / "model.pt").exists() else None
        return self._trajs[p]

    @property
    def traj(self) -> TrajModel | None:
        return self._traj("traj")

    @property
    def traj_preflop(self) -> TrajModel | None:
        return self._traj("traj_preflop")

    @cached_property
    def policy(self) -> Policy:
        return Policy(self.paths["policy"], device=self.device)

    @cached_property
    def card_sizer(self) -> CardSizer:
        return CardSizer(self.paths["card_sizing"], base=self.size_model)

    @cached_property
    def post_card_sizer(self) -> PostCardSizer | None:
        p = self.paths["post_card_sizing"]
        return PostCardSizer(p, base=self.size_model) if p and (ROOT / p / "cards.txt").exists() else None

    # ------------------------------------------------------------------ state -> features
    def _replay(self, s: GameState, need_actor: bool = True):
        """pokerkit replay with turn checks. Returns (state, full action list, actor index). need_actor=False: also
        return when nobody is to act (street complete or hand over; actor index None)."""
        from pokerkit import Automation, NoLimitTexasHoldem

        n = len(s.players)
        blinds = [_dec(s.small_blind), _dec(s.big_blind)] + [0] * (n - 2)
        st = NoLimitTexasHoldem.create_state(
            (Automation.ANTE_POSTING, Automation.BET_COLLECTION, Automation.BLIND_OR_STRADDLE_POSTING,
             Automation.CARD_BURNING, Automation.HAND_KILLING, Automation.CHIPS_PUSHING, Automation.CHIPS_PULLING),
            True, _dec(s.ante), blinds, _dec(s.big_blind), [_dec(v) for v in _stacks(s)], n)
        acts = [a.split("#")[0].strip() for a in s.actions]
        given = {int(a.split()[2][1:]) for a in acts if a.startswith("d dh")}
        deals = [f"d dh p{i + 1} ????" for i in range(n) if i + 1 not in given]
        full = deals + acts
        import warnings

        warnings.filterwarnings("ignore", message="A card being dealt", category=UserWarning)
        try:
            for a in full:
                p = a.split()
                if p[0] == "d":
                    (st.deal_hole if p[1] == "dh" else st.deal_board)(p[-1])
                    continue
                i = int(p[0][1:]) - 1
                if st.actor_index != i:
                    raise ValueError(f"{a!r}: p{i + 1} is not to act (p{(st.actor_index or 0) + 1} is)"
                                     if st.actor_index is not None else f"{a!r}: nobody is to act")
                if p[1] == "f":
                    st.fold()
                elif p[1] == "cc":
                    st.check_or_call()
                else:
                    st.complete_bet_or_raise_to(_dec(p[2]))
        except ValueError:
            raise
        except Exception as e:  # pokerkit raises ValueError mostly; normalize the rest
            raise ValueError(f"illegal state: {e}") from e
        if s.hero_cards:
            board = "".join(a.split()[2] for a in acts if a.startswith("d db"))
            dup = [s.hero_cards[k:k + 2] for k in (0, 2) if s.hero_cards[k:k + 2] in board]
            if dup:
                raise ValueError(f"hero_cards {dup} already on the board")
        if st.actor_index is None and need_actor:
            raise ValueError("nobody is to act: the hand is over or the next board card must be dealt ('d db ...')")
        return st, full, st.actor_index

    def _stats(self, s: GameState, i: int) -> dict:
        pop = self.population["by_site_stakes"].get(f"{s.site}|{s.stakes}", self.population["overall_median"])
        given = s.players[i].stats or PlayerStats()
        out = {k: (getattr(given, k) if getattr(given, k) is not None else pop[k])
               for k in [x for x in PLAYER_STATS if x != "hands_seen"] + SIZE_STATS}
        out.update(hands_seen=given.hands_seen, opens_seen=given.opens_seen, bets_seen=given.bets_seen)
        return out

    def features(self, s: GameState):
        x, rows, sts, idx = self.features_batch([s])
        return x, rows[0], sts[0], idx[0]

    def features_batch(self, states: list[GameState]):
        """Feature matrix for several states at once (one build_features call: ~20x faster per state than one by
        one). Returns (x n x columns, decision rows, pokerkit states, actor indices)."""
        reps = [self._replay(s) for s in states]
        rows, stat_cols = [], {}
        for r, (s, (st, full, i)) in enumerate(zip(states, reps)):
            acts = full + [f"p{i + 1} cc"]              # dummy action: replay emits the state BEFORE it
            hand = replay_hand(acts, _stacks(s), [s.small_blind, s.big_blind] + [0] * (len(s.players) - 2),
                               [s.ante] * len(s.players), hand_id="api")
            row = dict(hand[-1])
            row.update(site=s.site, stakes=s.stakes, seat_count=float(s.seat_count) if s.seat_count else np.nan,
                       date="", action="check", player=f"p{i + 1}")
            rows.append(row)
            # player features: hero, opponents not folded, villain (last bettor/raiser still in, else the only opponent)
            active = [k for k in range(len(s.players)) if st.statuses[k] and k != i]
            stats = {k: self._stats(s, k) for k in range(len(s.players))}
            last = next((int(h["seat"]) - 1 for h in reversed(hand[:-1]) if h["action"] in ("bet", "raise")), None)
            vil = last if last in active else (active[0] if len(active) == 1 else None)
            vals = {}
            for name in PLAYER_STATS:
                vals[f"hero_{name}"] = stats[i][name]
                vals[f"opp_{name}"] = np.mean([stats[k][name] for k in active]) if active else np.nan
                vals[f"vil_{name}"] = stats[vil][name] if vil is not None else np.nan
            for name in SIZE_STATS + ["opens_seen", "bets_seen"]:
                vals[f"hero_{name}"] = stats[i][name]
            for c, v in vals.items():
                stat_cols.setdefault(c, np.full(len(states), np.nan, np.float32))[r] = v
        X = build_features(pd.DataFrame(rows))
        for c, v in stat_cols.items():
            X[c] = v
        for c in self.categories:
            codes = X[c].cat.codes.astype("float32") if X[c].dtype.name == "category" else X[c]
            X[c] = codes.where(codes >= 0, np.nan)
        x = X[self.columns].to_numpy(np.float32)
        return x, rows, [r[0] for r in reps], [r[2] for r in reps]

    # ------------------------------------------------------------------ predict
    def predict(self, s: GameState, mode: Literal["sample", "argmax"] = "sample", seed: int | None = None,
                n_reasons: int = 5) -> Decision:
        return self.predict_batch([s], mode, seed, n_reasons)[0]

    def predict_batch(self, states: list[GameState], mode: Literal["sample", "argmax"] = "sample",
                      seed: int | None = None, n_reasons: int = 0, rng: np.random.Generator | None = None
                      ) -> list[Decision]:
        """predict() for several states with batched feature building and model calls (the simulator's path).
        Draws use one generator (rng, else default_rng(seed)) in state order, so a batch of one = predict()."""
        if not states:
            return []
        X, rows, sts, idxs = self.features_batch(states)
        rng = rng if rng is not None else np.random.default_rng(seed)
        n, cols = len(states), self.columns
        R = []                                          # per-state context
        for r, (s, row, st, i) in enumerate(zip(states, rows, sts, idxs)):
            pre = row["street"] == "preflop"
            can_raise = st.can_complete_bet_or_raise_to()
            key = "traj_preflop" if pre else "traj"
            R.append(dict(
                pre=pre, to_call=float(st.checking_or_calling_amount or 0.0), can_raise=can_raise,
                lo=float(st.min_completion_betting_or_raising_to_amount) if can_raise else None,
                hi=float(st.max_completion_betting_or_raising_to_amount) if can_raise else None,
                stack_known=s.players[i].stack is not None, key=key,
                traj=self._traj(key) if s.hero_cards else None, used_cards=bool(pre and s.hero_cards),
                post_cards=bool(not pre and s.hero_cards and self.post_card_sizer is not None),
                models={"action": self.paths["main"], "size": self.paths["sizing"]},
                board="".join(a.split()[2] for a in s.actions if a.startswith("d db"))))
            R[-1]["facing"] = R[-1]["to_call"] > 0

        # action probabilities, one model call per group of states
        from poker_player.cards import hand_class
        P = np.zeros((n, 3))
        pis = {}                                        # state -> 169 x 3 preflop policy (raising range)
        groups: dict = {}
        for r, c in enumerate(R):
            if c["traj"] is not None:
                g = ("traj", c["key"], c["pre"])
            elif c["used_cards"]:
                g = ("policy",)
            elif self.main_net is not None:
                g = ("net",)
            else:
                g = ("main",)
            groups.setdefault(g, []).append(r)
        for g, rs in groups.items():
            xs = X[rs]
            if g[0] == "traj":
                traj = R[rs[0]]["traj"]
                if g[2]:
                    pi = traj.preflop(xs)                   # k x 169 x 3
                    for j, r in enumerate(rs):
                        pis[r] = pi[j:j + 1]
                        P[r] = pi[j, hand_class(states[r].hero_cards)]
                else:
                    P[rs] = traj.predict(xs, [states[r].hero_cards for r in rs], [R[r]["board"] for r in rs])
                for r in rs:
                    R[r]["models"]["action"] = f"{self.paths[g[1]]} (latent-card policy, + main-model offset)"
            elif g[0] == "policy":
                pi = self.policy.predict(xs)
                for j, r in enumerate(rs):
                    pis[r] = pi[j:j + 1]
                    P[r] = pi[j, hand_class(states[r].hero_cards)]
                    R[r]["models"]["action"] = f"{self.paths['policy']} (+ premium rule)"
            elif g[0] == "net":
                P[rs] = self.main_net.predict(xs, [rows[r]["history"] for r in rs], [rows[r]["position"] for r in rs])
                for r in rs:
                    R[r]["models"]["action"] = f"{self.paths['main_net']} (neural, + action sequence)"
            else:
                P[rs] = self.main.predict(xs)

        # size distributions (given a bet/raise)
        Q: dict[int, np.ndarray] = {}
        can = [r for r in range(n) if R[r]["can_raise"]]
        if can:
            base = dict(zip(can, self.size_model.predict(X[can])))
            tg: dict = {}
            for r in can:
                c = R[r]
                if c["traj"] is not None and c["traj"].has_sizes:
                    tg.setdefault(c["key"], []).append(r)
                elif c["used_cards"]:
                    x = X[r:r + 1]
                    Rr = (Policy.raise_range(pis[r]) if x[0, cols.index("hero_acted_this_street")] == 0
                          else np.full((1, 169), np.nan))
                    Q[r] = self.card_sizer.predict(x, Rr)[0, hand_class(states[r].hero_cards)]
                    c["models"]["size"] = f"{self.paths['card_sizing']} (tilt of {self.paths['sizing']})"
                elif c["post_cards"]:
                    from poker_player.handstrength import hand_features

                    hs = np.array([hand_features(states[r].hero_cards, c["board"])], np.float32)
                    Q[r] = self.post_card_sizer.predict(X[r:r + 1], hs, np.array([hand_class(states[r].hero_cards)]))[0]
                    c["models"]["size"] = (f"{self.paths['post_card_sizing']} (hand-strength tilt of "
                                           f"{self.paths['sizing']})")
                else:
                    Q[r] = base[r]
            for key, rs in tg.items():
                q = R[rs[0]]["traj"].size_probs(X[rs], [states[r].hero_cards for r in rs], [R[r]["board"] for r in rs],
                                                np.stack([base[r] for r in rs]))
                for j, r in enumerate(rs):
                    Q[r] = q[j]
                    R[r]["models"]["size"] = f"{self.paths[key]} (card size head, offset {self.paths['sizing']})"

        out = []
        for r in range(n):
            out.append(self._finish(states[r], X[r:r + 1], rows[r], sts[r], idxs[r], R[r], P[r].astype(float),
                                    Q.get(r), mode, rng, n_reasons))
        return out

    def _finish(self, s, x, row, st, i, c, p, q, mode, rng, n_reasons) -> Decision:
        """Legality masks, size amounts and the draw for one state."""
        to_call, facing, can_raise, lo, hi = c["to_call"], c["facing"], c["can_raise"], c["lo"], c["hi"]
        stack_known = c["stack_known"]
        if not facing:
            p[0] = 0.0                                  # never fold for free
        if not can_raise:
            p[2] = 0.0
        p = p / p.sum()
        sizes = []
        if can_raise:
            q = q.astype(float)
            level = float(max(st.bets))
            pot = float(st.total_pot_amount)
            amounts, args = {}, (level, pot, to_call, float(st.bets[i]), lo, hi)
            for k in np.flatnonzero(q > 0):
                amounts[k] = self._amount(k, *args, v=self._within_value(k, s.site, row["street"], None))
            if not stack_known:                         # unknown stack: all-in has no amount, nothing above is capped
                hi = None
                if ALLIN in amounts:
                    amounts[ALLIN] = None
            elif lo == hi:                                # only an all-in raise is possible
                q = np.zeros_like(q)
                q[ALLIN] = 1.0
                amounts = {ALLIN: hi}
            sizes = [{"bucket": SIZE_CLASSES[k], "prob": float(q[k]), "raise_to": amounts[k]}
                     for k in np.flatnonzero(q > 0)]

        names = ["fold", "call" if facing else "check", "raise" if facing else "bet"]
        a = int(rng.choice(3, p=p)) if mode == "sample" else int(np.argmax(p))
        amount, bucket = None, None
        if a == 1 and facing:
            amount = min(to_call, float(st.stacks[i])) if stack_known else to_call
        if a == 2:
            ks = np.array([SIZE_CLASSES.index(z["bucket"]) for z in sizes])
            w = np.array([z["prob"] for z in sizes])
            k = int(rng.choice(ks, p=w / w.sum())) if mode == "sample" else int(ks[np.argmax(w)])
            bucket, amount = SIZE_CLASSES[k], next(z["raise_to"] for z in sizes if z["bucket"] == SIZE_CLASSES[k])
            if mode == "sample" and k != ALLIN and amount is not None:   # a real size from the bucket, not its median
                v = self._within_value(k, s.site, row["street"], rng)
                if v is not None:
                    amount = self._amount(k, *args, v=v)
                amount = self._round_amount(k, amount, *args[:2], args[3], args[4], args[5], float(s.big_blind),
                                            s.site, row["street"] == "preflop", rng)
        t = c["traj"]
        return Decision(player=i + 1, position=row["position"], street=row["street"], to_call=to_call,
                        action=names[a], amount=amount, size_bucket=bucket,
                        action_probs={names[j]: float(p[j]) for j in range(3) if facing or j > 0},
                        sizes=sizes, legal={"fold": facing, "check": not facing, "call": facing,
                                            "raise": can_raise, "min_raise_to": lo, "max_raise_to": hi},
                        used_cards=c["used_cards"] or t is not None or (c["post_cards"] and can_raise),
                        models=c["models"], reasons=self.reasons(x, a, n_reasons))

    @staticmethod
    def _amount(k, level, pot, to_call, put_in, lo, hi, v=None) -> float:
        """Raise-to amount (chips) for bucket k, clipped to the legal range. v: the size (multiple of the bet faced, or
        share of the pot for postflop bets); None = the bucket's fixed size."""
        if k == ALLIN:
            return hi
        size = v
        if k < len(PREFLOP):
            m = PRE_MULT[k] if size is None else size
            v = lo if PRE_MULT[k] is None else m * level
        elif k < len(PREFLOP) + len(POST_BET):
            v = put_in + (BET_FRAC[k - len(PREFLOP)] if size is None else size) * pot
        else:
            m = RAISE_MULT[k - len(PREFLOP) - len(POST_BET)] if size is None else size
            v = lo if RAISE_MULT[k - len(PREFLOP) - len(POST_BET)] is None else m * level
        return float(round(min(max(v, lo), hi), 2))

    def reasons(self, x: np.ndarray, a: int, n: int) -> list[dict]:
        """Top main-model feature contributions (log-odds, SHAP) to action class a."""
        if n <= 0:                                      # SHAP is ~0.35 s per call: skip it when nothing is asked
            return []
        contrib = self.main.booster.predict(x[:, :len(self.main.columns)], pred_contrib=True)[0]
        k = len(self.main.columns) + 1
        c = contrib[a * k:(a + 1) * k - 1]
        top = np.argsort(-np.abs(c))[:n]
        out = []
        for j in top:
            name, v = self.main.columns[j], x[0, j]
            if name in self.categories and np.isfinite(v):
                v = self.categories[name][int(v)]
            out.append({"feature": name, "value": None if isinstance(v, float) and not np.isfinite(v) else
                        (v if isinstance(v, str) else round(float(v), 4)), "contribution": round(float(c[j]), 4)})
        return out


__all__ = ["GameState", "Player", "PlayerStats", "Decision", "Predictor", "CONTEXTS", "context"]
