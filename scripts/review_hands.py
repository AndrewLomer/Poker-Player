"""Blind human review of model decisions (task 7.4): can a person tell the model's action from the real player's?

    python scripts/review_hands.py make   --n 80 --out reviews/r1     # build spots (needs data/ and models/)
    python scripts/review_hands.py review --out reviews/r1            # answer them in the terminal (resumable)
    python scripts/review_hands.py score  --out reviews/r1            # results -> reviews/r1/report.md

make: real decisions of TEST players (player bucket 0-9, after the cutoff; the same split as every eval), rebuilt
as GameStates with every player's earlier-hand stats exactly as scripts/eval_api.py does. For each spot the model
samples one action (Predictor.predict mode="sample"). Spots where the model's action reads exactly like the real one
are dropped (nothing to tell apart) and counted: that agreement rate is reported too. Streets are balanced by
default (n/4 each).

Cards (--cards). Whether a player's cards appear in the data depends on how the hand ended, so any split on it is
biased: shown cards mean the hand reached showdown (passive lines, never a fold), and on ABS/ONG/PTY hidden cards
mean it did not (more folds later, more uncontested bets). In the 2026-12-12 trial the model's option was a raise in
17 of 40 card spots vs 6 for the real one, and a fold in 3 of 40 hidden spots vs 11.
  hide (default): spots drawn from all decisions whatever the cards; cards are never shown and the model plays
                  without them. The unbiased test.
  show:           only spots whose cards are known, shown to the reviewer and given to the model; the model's draw
                  is resampled until it is not a fold (the real action never is). Still biased toward the passive
                  lines that reach showdown, so read its result as a lower bound on realism.
Amounts are rounded the same way on both sides (under 10 bb: 0.5 bb preflop, 1 bb postflop; 1 bb under 50 bb,
then 5 bb): real players pick round amounts and the model's sampled sizes are not round, which would give it away
without saying anything about its choices.

review: shows each spot (stacks, action so far, board, pot) and the two options in random order. Answer a / b (the
one you think the real player took) or t (can't tell); u undoes the last answer, q saves and quits. Answers are
saved after every spot in answers.json. key.json holds which option is real: don't open it before you're done.

score: share of decided spots where the reviewer picked the real player's action, with a 95% interval; 50% means
the model can't be told apart. Also by street, site and the model's action. The report has
aggregates only (no hands), so it can be copied into reports/.

iPoker is left out by default (stacks are unknown there, so spots can't show them).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from poker_player.features import player_bucket  # noqa: E402
from poker_player.review import describe, render, score  # noqa: E402

STREETS = ["preflop", "flop", "turn", "river"]


def candidates(folder: str, raw: str, cutoff: str) -> list[dict]:
    """Every test-player decision in one raw file, as a spot plus the GameState arguments and the real action."""
    from pokerkit import HandHistory

    from eval_api import PSTATS, SSTATS, stats_dict

    name = Path(raw).name.replace(" ", "_").replace(".phhs", ".parquet")
    dec = pd.read_parquet(ROOT / "data/processed/decisions_v2" / folder / name,
                          columns=["hand_id", "player", "street", "date", "seat_count"])
    dec["idx"] = dec["hand_id"].str.rsplit("/", n=1).str[-1].astype(int)
    late = dec.groupby("idx")["date"].first().astype(str) > cutoff
    dec["test"] = player_bucket(dec["player"]).to_numpy() < 10
    want = set(dec.loc[dec["test"] & dec["idx"].map(late), "idx"])
    if not want:
        return []
    ps = pd.read_parquet(ROOT / "data/processed/player_stats_v1" / folder / name)
    ps = ps[ps["hand_idx"].isin(want)].set_index(["hand_idx", "player"])
    ss = pd.read_parquet(ROOT / "data/processed/sizing_stats_v1" / folder / name).set_index(["hand_id", "player"])
    site, stakes = folder.split("-")[0], folder.split("_")[-2]
    by_hand = {k: g for k, g in dec[dec["idx"].isin(want)].groupby("idx")}
    with open(raw, "rb") as fh, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hands = list(HandHistory.load_all(fh))
    out = []
    for idx in sorted(want):
        if idx >= len(hands):
            break
        hh, rows = hands[idx], by_hand[idx]
        stacks = [float(x) for x in hh.starting_stacks]
        blinds = [float(x) for x in hh.blinds_or_straddles]
        antes = [float(x) for x in (hh.antes or [0] * len(stacks))]
        if not np.isfinite(stacks).all() or any(blinds[2:]) or len(set(antes)) > 1 or blinds[0] < 0 or blinds[1] <= 0:
            continue
        names = list(hh.players)
        hid = rows["hand_id"].iloc[0]
        acts = [a for a in hh.actions if a.split()[1] in ("f", "cc", "cbr", "db", "dh")]
        holes = {int(a.split()[2][1:]) - 1: a.split()[3] for a in acts
                 if a.startswith("d dh") and "?" not in a.split()[3]}
        seat_count = rows["seat_count"].iloc[0]
        players = [{"stack": stacks[k], "name": nm,
                    "stats": stats_dict(ps.loc[(idx, nm)] if (idx, nm) in ps.index else None, PSTATS) or None}
                   for k, nm in enumerate(names)]
        k = 0
        for j, a in enumerate(acts):
            p = a.split()
            if p[0] == "d":
                continue
            r = rows.iloc[k]
            k += 1
            if not r["test"]:
                continue
            seat = int(p[0][1:]) - 1
            sz = stats_dict(ss.loc[(hid, names[seat])] if (hid, names[seat]) in ss.index else None, SSTATS)
            pl = [dict(q) for q in players]
            if sz:
                pl[seat] = {**pl[seat], "stats": {**(pl[seat]["stats"] or {}), **sz}}
            past = [x for x in acts[:j] if not x.startswith("d dh")]
            out.append({
                "site": site, "stakes": stakes, "street": r["street"], "seat": seat,
                "cards": holes.get(seat), "bb": blinds[1], "sb": blinds[0], "ante": antes[0], "stacks": stacks,
                "actions": past, "real": [p[1], float(p[2]) if p[1] == "cbr" else None],
                "state": dict(site=site, stakes=stakes, big_blind=blinds[1], small_blind=blinds[0], ante=antes[0],
                              players=pl, actions=past,
                              seat_count=None if pd.isna(seat_count) else int(seat_count)),
            })
    return out


def draw(P, state, rng, no_fold: bool, tries: int = 200):
    """One sampled model decision. no_fold: the real player's cards are shown, so the hand reached showdown and the
    real action is not a fold; draw from the model given the same condition (resample until it is not a fold).
    None if every try folds."""
    for _ in range(tries if no_fold else 1):
        d = P.predict(state, mode="sample", seed=rng.randrange(2**31), n_reasons=0)
        if not (no_fold and d.action == "fold"):
            return d
    return None


def cmd_make(a) -> None:
    from poker_player.predict import GameState, Predictor

    out = ROOT / a.out
    if (out / "key.json").exists() and not a.force:
        sys.exit(f"{out} already has a review set (--force to replace it; answers would no longer match)")
    rng = random.Random(a.seed)
    folders = sorted(Path(f).name for f in glob.glob(str(ROOT / "data/raw/handhq/*"))
                     if Path(f).name.split("-")[0] in a.sites)
    pool = []
    for folder in folders:
        raws = sorted(glob.glob(str(ROOT / "data/raw/handhq" / folder / "*" / "*.phhs")))
        random.Random(f"{a.seed}-{folder}").shuffle(raws)
        got = 0
        for raw in raws:
            if got >= a.files_per_folder:
                break
            c = candidates(folder, raw, a.cutoff)
            if c:
                pool += c
                got += 1
        print(f"{folder}: {got} files, pool {len(pool):,}", flush=True)
    rng.shuffle(pool)
    P = Predictor()
    quota = {s: a.n // 4 + (i < a.n % 4) for i, s in enumerate(STREETS)} if a.balanced else None
    taken = {s: 0 for s in STREETS}
    taken_cards = {s: 0 for s in STREETS}
    tried = {s: 0 for s in STREETS}
    agreed = {s: 0 for s in STREETS}
    always_fold = {s: 0 for s in STREETS}
    spots, key = [], {}
    if a.cards == "show":
        pool = [c for c in pool if c["cards"] is not None]
    else:
        for c in pool:
            c["cards"] = None
    for c in pool:
        s = c["street"]
        if quota:
            if taken[s] >= quota[s]:
                continue
        elif len(spots) >= a.n:
            break
        try:
            d = draw(P, GameState(**c["state"], hero_cards=c["cards"]), rng, no_fold=c["cards"] is not None)
        except ValueError:
            continue
        if d is None:                                   # the model (almost) always folds where the real player didn't
            always_fold[s] += 1
            continue
        if d.action in ("bet", "raise") and d.amount is None:
            continue
        model = ["f" if d.action == "fold" else "cc" if d.action in ("check", "call") else "cbr", d.amount]
        texts = [describe(c, *c["real"]), describe(c, *model)]
        tried[s] += 1
        if texts[0] == texts[1]:
            agreed[s] += 1
            continue
        sid = f"s{len(spots) + 1:03d}"
        human = rng.choice("ab")
        opts = texts if human == "a" else texts[::-1]
        view = {k: c[k] for k in ("site", "stakes", "street", "seat", "cards", "bb", "sb", "ante", "stacks", "actions")}
        spots.append({"id": sid, **view, "a": opts[0], "b": opts[1]})
        key[sid] = {"human": human, "street": s, "site": c["site"], "cards_known": c["cards"] is not None,
                    "model_action": d.action, "real": texts[0], "model": texts[1],
                    "model_probs": d.action_probs}
        taken[s] += 1
        taken_cards[s] += c["cards"] is not None
        if quota and all(taken[t] >= quota[t] for t in STREETS):
            break
    out.mkdir(parents=True, exist_ok=True)
    (out / "spots.json").write_text(json.dumps(spots, indent=1))
    (out / "key.json").write_text(json.dumps(key, indent=1))
    meta = {"n": len(spots), "seed": a.seed, "sites": a.sites, "cutoff": a.cutoff, "cards": a.cards,
            "balanced": a.balanced, "tried": tried, "agreed": agreed, "always_fold": always_fold, "taken": taken, "with_cards": taken_cards,
            "pool": len(pool)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "answers.json").unlink(missing_ok=True)
    short = {s: quota[s] - taken[s] for s in STREETS if taken[s] < quota[s]} if quota else {}
    print(f"{len(spots)} spots -> {out}/spots.json"
          + (f"; short of the quota on {short} (raise --files-per-folder)" if short else ""))
    print("model action read the same as the real one in "
          + ", ".join(f"{s} {agreed[s]}/{tried[s]}" for s in STREETS if tried[s]) + " spots (dropped)")


def show(spot: dict, i: int, n: int) -> str:
    return (f"\n=== Spot {i}/{n} ({spot['id']}) " + "=" * 40 + "\n" + render(spot)
            + f"\n\n  a) {spot['a']}\n  b) {spot['b']}\n")


def cmd_review(a, inp=input, out_fn=print) -> None:
    out = ROOT / a.out
    spots = json.loads((out / "spots.json").read_text())
    path = out / "answers.json"
    answers = json.loads(path.read_text()) if path.exists() else {}
    order = [s["id"] for s in spots]
    by_id = {s["id"]: s for s in spots}
    out_fn(f"{len(spots)} spots, {len(answers)} answered. Which option did the real player take? "
           "a / b, t = can't tell, u = undo last, q = quit")
    history = [sid for sid in order if sid in answers]
    while True:
        todo = [sid for sid in order if sid not in answers]
        if not todo:
            out_fn(f"All {len(spots)} answered. Run: python scripts/review_hands.py score --out {a.out}")
            return
        sid = todo[0]
        out_fn(show(by_id[sid], order.index(sid) + 1, len(spots)))
        ans = inp("Real player's action [a/b/t, u, q]: ").strip().lower()
        if ans == "q":
            out_fn(f"Saved {len(answers)} answers.")
            return
        if ans == "u":
            if history:
                answers.pop(history.pop())
                path.write_text(json.dumps(answers, indent=1))
            continue
        if ans not in ("a", "b", "t"):
            out_fn("Type a, b, t, u or q.")
            continue
        answers[sid] = ans
        history.append(sid)
        path.write_text(json.dumps(answers, indent=1))


def fmt(r: dict) -> str:
    if not r["decided"]:
        return f"{r['answered']:>4} answered, {r['cant_tell']:>3} can't tell, none decided"
    return (f"{r['answered']:>4} answered, {r['cant_tell']:>3} can't tell, picked the real player "
            f"{r['picked_human']:>3}/{r['decided']:<3} = {r['rate']:5.1%} (95% CI {r['ci_low']:.0%}-{r['ci_high']:.0%})")


def cmd_score(a) -> None:
    out = ROOT / a.out
    key = json.loads((out / "key.json").read_text())
    path = out / "answers.json"
    answers = json.loads(path.read_text()) if path.exists() else {}
    meta = json.loads((out / "meta.json").read_text())
    if not answers:
        sys.exit("no answers yet: run review first")
    res = score(key, answers)
    tried, agreed = meta["tried"], meta["agreed"]
    L = ["# Blind review: model vs real player", "",
         f"{res['all']['answered']} of {meta['n']} spots answered. Built by scripts/review_hands.py from test-split "
         f"decisions ({', '.join(meta['sites'])}; seed {meta['seed']}). 50% = the reviewer can't tell the model from "
         "the real player; well above 50% = the model is recognisable.", "",
         "```", "all            " + fmt(res["all"])]
    names = {"street": "Street", "site": "Site", "model_action": "Model's action"}
    for field, title in names.items():
        L.append(f"\n{title}:")
        for g, r in res[field].items():
            L.append(f"  {g:<12} " + fmt(r))
    L += ["```", "",
          "Spots where the model's sampled action read exactly like the real one were dropped before review: "
          + ", ".join(f"{s} {agreed[s]}/{tried[s]} ({agreed[s] / tried[s]:.0%})" for s in STREETS if tried[s]) + ".",
          ("Cards hidden: spots drawn from all test decisions, the model played without cards (unbiased)."
           if meta["cards"] == "hide" else
           "Cards shown: only hands that reached showdown, so neither option is a fold (the model's action is drawn "
           "given that it does not fold) and the real lines lean passive; read the result as a lower bound. Spots "
           "skipped because the model folded in all 200 draws: "
           + ", ".join(f"{s} {meta['always_fold'][s]}" for s in STREETS) + "."),
          "Amounts are rounded the same way on both options (0.5 bb steps preflop under 10 bb, else 1 bb, 5 bb above 50 bb).", ""]
    (out / "report.md").write_text("\n".join(L))
    print("\n".join(L))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="build a review set")
    m.add_argument("--n", type=int, default=80)
    m.add_argument("--out", default="reviews/r1")
    m.add_argument("--sites", nargs="+", default=["ABS", "FTP", "ONG", "PS", "PTY"])
    m.add_argument("--files-per-folder", type=int, default=2)
    m.add_argument("--cutoff", default="2009-07-18")
    m.add_argument("--cards", choices=["hide", "show"], default="hide",
                   help="hide: all spots, no cards (unbiased); show: only spots with known cards (biased, see above)")
    m.add_argument("--natural", dest="balanced", action="store_false",
                   help="streets in their natural mix (default: n/4 per street)")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--force", action="store_true")
    for name in ("review", "score"):
        q = sub.add_parser(name)
        q.add_argument("--out", default="reviews/r1")
    a = ap.parse_args(argv)
    {"make": cmd_make, "review": cmd_review, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
