"""Combine the main model and the preflop card model, and measure showdown bias.

    python scripts/card_consistency.py --main models/main --cards models/cards_v2

Before any action every hand class c is dealt with probability prior(c), so by Bayes
    pi(a | c, x) = pi(a | x) * P(c | a, x) / prior(c)   for a in {call/check, raise}
    pi(fold | c, x) = 1 - pi(call | c, x) - pi(raise | c, x)
The main model gives pi(a | x) from ALL decisions; the card model gives P(c | a, x) from shown hands.
If shown hands over-represent strong classes, the implied fold share goes NEGATIVE for them: the
size of that negative mass measures the showdown bias. Also checks how often cards are shown after
preflop all-ins (should be ~always: an unbiased anchor subset). Writes reports/cards/.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from poker_player.cards import CLASS_NAMES, CLASS_PRIOR, N_CLASSES  # noqa: E402
from train_cards import CardNet, Prep, predict  # noqa: E402


def load_card_model(path: Path, dev: str):
    meta = json.loads((path / "meta.json").read_text())
    prep = Prep.__new__(Prep)
    for k, v in meta["prep"].items():
        setattr(prep, k, np.asarray(v) if k in ("mean", "std") else v)
    a = meta["args"]
    model = CardNet(meta["n_num"], prep.cat_sizes, a["hidden"], a["layers"]).to(dev)
    model.load_state_dict(torch.load(path / "model.pt", map_location=dev))
    return model, prep, meta


def shown_rates(path: str) -> pd.DataFrame:
    import pyarrow.parquet as pq
    d = pq.read_table(path, columns=["street", "action", "is_allin", "hole_cards", "to_call_bb", "stack_bb"]).to_pandas()
    d = d[d["street"] == "preflop"]
    kind = np.select(
        [(d["action"] == "call") & d["is_allin"], d["action"] == "call",
         (d["action"] == "raise") & d["is_allin"], d["action"] == "raise", d["action"] == "check"],
        ["call all-in", "call", "raise all-in", "raise", "check"], "fold")
    return pd.DataFrame({"kind": kind, "shown": d["hole_cards"].notna().to_numpy()}).groupby("kind")["shown"].agg(["size", "sum"])


def grid(values: np.ndarray) -> str:
    """13 x 13 chart, aces top-left; suited above the diagonal."""
    ranks = "AKQJT98765432"
    lines = ["|    | " + " | ".join(ranks) + " |", "|" + "---|" * 14]
    for i, r1 in enumerate(ranks):
        row = []
        for j, r2 in enumerate(ranks):
            name = r1 + r2 if i == j else (r1 + r2 + "s" if i < j else r2 + r1 + "o")
            row.append(f"{values[CLASS_NAMES.index(name)] * 100:.0f}")
        lines.append(f"| {r1}  | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", default="models/main")
    ap.add_argument("--cards", default="models/cards_v2")
    ap.add_argument("--features", default="data/processed/features_v4")
    ap.add_argument("--rows", type=int, default=300_000, help="random preflop test rows to analyze")
    ap.add_argument("--anchor-files", type=int, default=2000)
    ap.add_argument("--out", default="reports/cards")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- preflop test rows (all actions, not only shown ones)
    fm = json.loads((Path(args.features) / "meta.json").read_text())
    cols, k, n = fm["columns"], len(fm["columns"]), fm["rows"]["test"]
    X = np.fromfile(Path(args.features) / "test.X.f32", np.float32).reshape(n, k)
    pre = np.flatnonzero(X[:, cols.index("street")] == 0)
    rows = np.sort(np.random.default_rng(0).choice(pre, min(args.rows, len(pre)), replace=False))
    X = X[rows]
    main = lgb.Booster(model_file=str(Path(args.main) / "model.txt"))
    pi = main.predict(X, num_threads=12)                            # fold, call/check, raise

    model, prep, cmeta = load_card_model(Path(args.cards), dev)
    assert cmeta["columns"] == cols
    facing = X[:, cols.index("facing_bet")] > 0
    d = {"X": X, "cls": np.zeros(len(X), np.int64)}
    p_call = predict(model, prep, d, dev, act=np.where(facing, 1, 0))   # check when not facing a bet
    p_raise = predict(model, prep, d, dev, act=np.full(len(X), 2))
    call = pi[:, [1]] * p_call / CLASS_PRIOR
    rais = pi[:, [2]] * p_raise / CLASS_PRIOR
    fold = 1 - call - rais                                           # rows x 169

    raises = np.minimum(X[:, cols.index("raises_this_street")], 2).astype(int)
    pos = np.array(fm["categories"]["position"] + ["?"], dtype=object)[
        np.nan_to_num(X[:, cols.index("position")], nan=len(fm["categories"]["position"])).astype(int)]
    spot = np.where(~facing, "BB option (no bet)", np.select([raises == 0, raises == 1], ["unopened", "facing 1 raise"], "facing 2+ raises"))

    neg = np.clip(-fold, 0, None)
    row_neg = (neg * CLASS_PRIOR).sum(1)                             # share of dealt hands with fold < 0, weighted by size
    df = pd.DataFrame({"spot": spot, "neg_mass": row_neg, "any_neg_5pts": (fold < -0.05).any(1),
                       "p_fold": pi[:, 0], "p_call": pi[:, 1], "p_raise": pi[:, 2]})
    by_spot = df.groupby("spot").agg(rows=("neg_mass", "size"), mean_neg_mass=("neg_mass", "mean"),
                                     share_rows_any_neg=("any_neg_5pts", "mean"), p_fold=("p_fold", "mean"),
                                     p_call=("p_call", "mean"), p_raise=("p_raise", "mean"))
    by_spot.to_csv(out / "consistency_by_spot.csv")
    cls_neg = pd.DataFrame({"class": CLASS_NAMES, "mean_implied_fold": fold.mean(0),
                            "share_rows_fold_below_-5pts": (fold < -0.05).mean(0)})
    cls_neg = cls_neg.sort_values("share_rows_fold_below_-5pts", ascending=False)
    cls_neg.to_csv(out / "consistency_by_class.csv", index=False)

    # ---- example chart: unopened CO, 6-handed (num_players 6)
    m = (spot == "unopened") & (pos == "CO") & (X[:, cols.index("num_players")] == 6)
    chart_r, chart_f = rais[m].mean(0), fold[m].mean(0)

    # ---- anchor: are preflop all-ins always shown?
    files = sorted(glob.glob("data/processed/decisions_v2/*/*.parquet"))
    files = random.Random(0).sample(files, min(args.anchor_files, len(files)))
    with ProcessPoolExecutor(8) as pool:
        sr = pd.concat(pool.map(shown_rates, files, chunksize=20)).groupby(level=0).sum()
    sr["shown_pct"] = sr["sum"] / sr["size"] * 100
    sr.to_csv(out / "shown_rate_preflop.csv")

    tot = float((neg * CLASS_PRIOR).sum(1).mean())
    L = ["# Card model consistency check", "",
         f"Main model `{args.main}`, card model `{args.cards}`, {len(X):,} random preflop test decisions.", "",
         "Implied fold share for hand c = 1 - pi(call|x) P(c|call,x)/prior(c) - pi(raise|x) P(c|raise,x)/prior(c).",
         "Negative = the shown-hand ranges put more of that hand into calls/raises than are dealt: showdown bias.", "",
         f"**Mean negative mass** (share of all dealt hands that the implied fold share is short by): {tot * 100:.2f}%", "",
         "## By spot", "", by_spot.round(4).to_string(), "",
         "## Hand classes most often with implied fold < -5 pts", "",
         cls_neg.head(20).round(3).to_string(index=False), "",
         f"## Unopened CO, 6 players dealt ({int(m.sum()):,} rows): implied RAISE % per hand", "", grid(chart_r), "",
         "## Same spot: implied FOLD % per hand (negative = inconsistent)", "", grid(chart_f), "",
         "## Preflop shown rate by action (anchor check)", "", sr.round(2).to_string(), ""]
    (out / "consistency.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
