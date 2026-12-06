"""Evaluate the preflop card-dependent size model (poker_player.models.CardSizer) on test.

    python scripts/eval_sizing_cards.py --out reports/sizing/sizing_cards_v1.md

1. Shown test raises: log loss of the size given the shown hand class, for sizing_v2 (no cards), the naive
   shown-row card model, the tilt alone, and the tilt + rescaling (first decisions only). Shown rows are a
   selected sample, so these numbers favour the naive model by construction.
2. All-in anchor: a preflop all-in raise is shown iff it is called, which does not depend on the shover's
   cards, so shown all-in hands are a fair sample of all-in hands. Score log P(shown class | all-in, x) with
   the implied posterior range(c) * P(all-in | c, x) / sum: higher = the model knows WHICH hands shove.
3. What the model says (all first-decision unopened raises, shown or not): average open size and all-in share
   by hand group.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.cards import CLASS_NAMES, preflop_equity  # noqa: E402
from poker_player.models import CardSizer, Policy  # noqa: E402
from poker_player.sizing import ALLIN, PREFLOP, card_features  # noqa: E402

GROUPS = {"AA-QQ": ["AA", "KK", "QQ"], "JJ-99": ["JJ", "TT", "99"], "88-22": [f"{r}{r}" for r in "8765432"],
          "AK": ["AKs", "AKo"], "AQ-AJ": ["AQs", "AQo", "AJs", "AJo"],
          "suited connectors": ["T9s", "98s", "87s", "76s", "65s", "54s"],
          "weak offsuit": ["K7o", "Q6o", "J5o", "T6o", "95o", "84o"]}
MID = np.array([1.75, 2.5, 3.0, 3.5, 4.0, 5.0])  # rough multiple per preflop bucket


def ll(p) -> float:
    return float(-np.log(np.clip(p, 1e-12, 1)).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/sizing_v2")
    ap.add_argument("--model", default="models/sizing_cards_v1")
    ap.add_argument("--shown-rows", type=int, default=20000)
    ap.add_argument("--all-rows", type=int, default=10000)
    ap.add_argument("--out", default="reports/sizing/sizing_cards_v1.md")
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.data)
    meta = json.loads((root / "meta.json").read_text())
    cols = meta["columns"]
    n = meta["rows"]["test"]
    X = np.fromfile(root / "test.X.f32", np.float32).reshape(n, len(cols))
    cls = np.fromfile(root / "test.cls.i16", np.int16).astype(np.int64)
    y = np.fromfile(root / "test.size.i8", np.int8).astype(np.int64)
    pre = X[:, cols.index("street")] == 0
    first = X[:, cols.index("hero_acted_this_street")] == 0
    rng = np.random.default_rng(0)
    pol, sizer = Policy(), CardSizer(args.model)

    def run(idx):
        x = X[idx]
        pi = pol.predict(x)
        R = np.where(first[idx][:, None], Policy.raise_range(pi), np.nan)
        P2 = sizer.base.predict(x)
        tilt = sizer.predict(x, R, rescale=False)
        fixed = sizer.predict(x, R)
        naive = sizer.cards.predict(np.hstack([np.repeat(x, 169, 0), np.tile(card_features(np.arange(169)), (len(x), 1))]))
        naive = naive.reshape(len(x), 169, -1) * (P2[:, None, :] > 0)
        naive /= naive.sum(2, keepdims=True)
        return {"R": Policy.raise_range(pi), "sizing_v2": P2, "naive": naive, "tilt": tilt, "fixed": fixed}

    # ---- 1. shown rows
    sh = np.flatnonzero(pre & (cls >= 0))
    sh = np.sort(rng.choice(sh, min(args.shown_rows, len(sh)), replace=False))
    M = run(sh)
    print(f"shown rows scored: {len(sh):,} | {time.time() - t0:.0f}s", flush=True)
    c, k = cls[sh], y[sh]
    ar = np.arange(len(sh))
    rows = []
    for name, m in [("all shown", np.ones(len(sh), bool)), ("first decision", first[sh]),
                    ("later decision", ~first[sh]), ("all-in", k == ALLIN), ("not all-in", k != ALLIN)]:
        r = {"slice": name, "rows": int(m.sum()), "sizing_v2": ll(M["sizing_v2"][ar, k][m])}
        for mod in ["naive", "tilt", "fixed"]:
            r[mod] = ll(M[mod][ar, c, k][m])
        rows.append(r)
    S1 = pd.DataFrame(rows)

    # ---- 2. all-in anchor (first decisions)
    ai = np.flatnonzero(pre & first & (cls >= 0) & (y == ALLIN))
    A = run(ai)
    c_ai = cls[ai]
    a2 = np.arange(len(ai))
    eq = preflop_equity()
    anchor = []
    for name in ["range only", "naive", "tilt", "fixed"]:
        if name == "range only":
            post = A["R"]
        else:
            post = A["R"] * A[name][:, :, ALLIN]
            post = post / post.sum(1, keepdims=True)
        anchor.append({"model": name, "log P(shown class)": float(np.log(post[a2, c_ai]).mean()),
                       "implied equity": float((post * eq).sum(1).mean())})
    anchor.append({"model": "shown hands (truth)", "log P(shown class)": np.nan, "implied equity": float(eq[c_ai].mean())})
    S2 = pd.DataFrame(anchor)
    print(f"all-in anchor rows: {len(ai):,} | {time.time() - t0:.0f}s", flush=True)

    # ---- 3. what the model says, all first-decision unopened raises (shown or not)
    op = np.flatnonzero(pre & first & (X[:, cols.index("raises_this_street")] == 0))
    op = np.sort(rng.choice(op, min(args.all_rows, len(op)), replace=False))
    O = run(op)
    prof = []
    for g, names in GROUPS.items():
        idx = [CLASS_NAMES.index(h) for h in names]
        r = {"hands": g}
        for mod in ["fixed", "naive"]:
            p = O[mod][:, idx, :]
            nonai = p[:, :, :len(PREFLOP)]
            r[f"open x ({mod})"] = float(((nonai / nonai.sum(2, keepdims=True)) @ MID).mean())
            r[f"all-in % ({mod})"] = float(100 * p[:, :, ALLIN].mean())
            r[f"min-raise % ({mod})"] = float(100 * p[:, :, 0].mean())
        prof.append(r)
    S3 = pd.DataFrame(prof)
    allin_marg = {mod: float(100 * (O["R"] * O[mod][:, :, ALLIN]).sum(1).mean()) for mod in ["fixed", "naive", "tilt"]}
    allin_marg["sizing_v2"] = float(100 * O["sizing_v2"][:, ALLIN].mean())

    def block(df):
        return "```\n" + df.round(4).to_string(index=False) + "\n```"
    L = [f"# Preflop card-dependent sizing `{args.model}`", "",
         "Tilt of sizing_v2 by P_cards / P_public (both fit on shown raises), rescaled on first decisions so the "
         "policy_v4 raising range averages back to sizing_v2 (poker_player.models.CardSizer).", "",
         f"## 1. Log loss of the size on shown test raises ({len(sh):,} sampled)", "",
         "Shown rows are a selected sample: the naive model is fit to exactly that selection.", "", block(S1), "",
         f"## 2. All-in anchor ({len(ai):,} shown first-decision all-in raises; shown iff called, so unbiased)", "",
         "Higher log P = the model better knows which hands shove.", "", block(S2), "",
         f"## 3. What the model says: {len(op):,} first-decision unopened raises (shown or not)", "",
         "Average non-all-in open size, all-in share and min-raise share per hand group.", "", block(S3), "",
         "All-in share of opens over the range (%): " + ", ".join(f"{k} {v:.2f}" for k, v in allin_marg.items()), ""]
    Path(args.out).write_text("\n".join(L))
    print("\n".join(L))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
