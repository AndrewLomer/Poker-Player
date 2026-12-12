"""What matters most to the model's decisions, by street (task 7.5): what-ifs averaged over real test spots.

    python scripts/explain_importance.py --per-street 500 --out reports/eval/explain

Spots are test-player decisions (player bucket 0-9, after 2009-07-18; ABS FTP ONG PS PTY) rebuilt exactly as
scripts/eval_api.py does, with every player's earlier-hand stats. For each spot one input is changed at a time and the
same Predictor is asked again (the model that really decides: the neural main model without cards, the card model
with them). The effect is the total variation distance between the two action distributions (fold / check-call /
bet-raise): the share of decisions that would change. Changes:
  your stats        the acting player's stats -> none (a new player; population values)
  opponents' stats  every other player's stats -> none
  stacks            every stack -> 100 bb
  bet faced x2      the bet the player faces doubled (only spots facing a bet; skipped where illegal)
  stakes            25NL <-> 400NL (spots at 200NL+ moved to 25NL, others to 400NL)
  cards             the player's cards removed (only spots whose cards are known, i.e. hands that reached
                    showdown: a selected sample, so read it as a rough size, not an exact one)
All but 'cards' are measured without cards, on all spots.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from poker_player.explain import _last_bet, _probs, _with_players  # noqa: E402
from poker_player.features import STAKES  # noqa: E402
from poker_player.predict import GameState, Predictor  # noqa: E402

STREETS = ["preflop", "flop", "turn", "river"]
GROUPS = ["your stats", "opponents' stats", "stacks", "bet faced x2", "stakes", "cards"]


def tv(p, q) -> float:
    return 0.5 * float(np.abs(np.asarray(p) - np.asarray(q)).sum())


def whatifs(P, c) -> dict:
    s = GameState(**c["state"])
    actor = c["seat"]
    base = _probs(P.predict(s, mode="argmax", n_reasons=0))
    out = {}

    def run(name, st):
        try:
            out[name] = tv(_probs(P.predict(st, mode="argmax", n_reasons=0)), base)
        except ValueError:
            pass

    run("your stats", _with_players(s, lambda i, p: {**p, "stats": None} if i == actor else p))
    run("opponents' stats", _with_players(s, lambda i, p: p if i == actor else {**p, "stats": None}))
    run("stacks", _with_players(s, lambda i, p: {**p, "stack": 100 * s.big_blind}))
    j = _last_bet(s, actor)
    if j is not None:
        p = s.actions[j].split()
        acts = list(s.actions)
        acts[j] = f"{p[0]} cbr {round(float(p[2]) * 2, 2):g}"
        run("bet faced x2", s.model_copy(update={"actions": acts}))
    other = STAKES[0] if STAKES.index(s.stakes) >= STAKES.index("200NLH") else "400NLH"
    run("stakes", s.model_copy(update={"stakes": other}))
    if c["cards"]:
        try:
            with_cards = _probs(P.predict(s.model_copy(update={"hero_cards": c["cards"]}), mode="argmax", n_reasons=0))
            out["cards"] = tv(with_cards, base)
        except ValueError:
            pass
    return out


def main() -> None:
    from review_hands import candidates

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-street", type=int, default=500)
    ap.add_argument("--files-per-folder", type=int, default=2)
    ap.add_argument("--sites", nargs="+", default=["ABS", "FTP", "ONG", "PS", "PTY"])
    ap.add_argument("--cutoff", default="2009-07-18")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/eval/explain")
    a = ap.parse_args()
    t0 = time.time()
    pool = []
    folders = sorted(Path(f).name for f in glob.glob(str(ROOT / "data/raw/handhq/*"))
                     if Path(f).name.split("-")[0] in a.sites)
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
    random.Random(a.seed).shuffle(pool)
    P = Predictor()
    rows, taken = [], {s: 0 for s in STREETS}
    for c in pool:
        if taken[c["street"]] >= a.per_street:
            continue
        try:
            r = whatifs(P, c)
        except ValueError:
            continue
        taken[c["street"]] += 1
        rows.append({"street": c["street"], "site": c["site"], **r})
        if all(v >= a.per_street for v in taken.values()):
            break
    df = pd.DataFrame(rows)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    def table(stat):
        t = pd.DataFrame({g: [stat(df.loc[df["street"] == s, g].dropna()) for s in STREETS] +
                          [stat(df[g].dropna())] for g in GROUPS if g in df}, index=STREETS + ["all"]).T
        return t

    mean = table(lambda x: x.mean() if len(x) else np.nan)
    big = table(lambda x: (x > 0.10).mean() if len(x) else np.nan)
    n = table(lambda x: len(x))
    fmt = lambda t: t.to_string(float_format=lambda v: f"{v:6.1%}")
    L = ["# What matters most to the model's decisions", "",
         f"{len(df):,} test-player decisions ({', '.join(a.sites)}; {a.per_street} per street, seed {a.seed}), "
         f"built by scripts/explain_importance.py in {(time.time() - t0) / 60:.0f} min. One input changed at a time, "
         "same model; effect = share of decisions that change (total variation distance between the action "
         "distributions). Script docstring has the exact changes.", "",
         "Mean effect:", "", "```", fmt(mean), "```", "",
         "Share of spots where the change moves more than 10% of decisions:", "", "```", fmt(big), "```", "",
         "Spots measured:", "", "```", n.to_string(float_format=lambda v: f"{v:6.0f}"), "```", "",
         "'cards' is measured only on spots whose cards are known (hands that reached showdown), so it is a "
         "selected sample. 'bet faced x2' only on spots facing a bet where doubling it is legal.", ""]
    (out / "report.md").write_text("\n".join(L))
    (out / "summary.json").write_text(json.dumps({"mean": json.loads(mean.to_json()),
                                                  "over_10pct": json.loads(big.to_json()),
                                                  "n": json.loads(n.to_json())}, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
