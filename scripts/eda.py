"""Exploratory analysis of decisions_v2 (to-do 3.5), streamed file by file.

    python scripts/eda.py --workers 8

Each worker reads a few columns of one parquet file and returns small group
counts; only those are merged, so RAM stays low. Writes CSVs and a Markdown
summary to reports/eda/.
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COLS = ["hand_id", "player", "position", "street", "hole_cards", "stack_bb", "eff_stack_bb",
        "to_call_bb", "raises_this_street", "action", "size_pct_pot", "is_allin", "site", "stakes",
        "date", "seat_count", "num_players"]
CLASS = {"fold": "fold", "check": "call", "call": "call", "bet": "raise", "raise": "raise"}
DEPTH_BINS = [0, 20, 40, 80, 120, 175, 250, np.inf]
DEPTH_LABELS = ["<20", "20-40", "40-80", "80-120", "120-175", "175-250", "250+"]
SIZE_BINS = [0, .25, .40, .55, .70, .85, 1.05, 1.5, np.inf]  # size_pct_pot is a fraction of the pot
SIZE_LABELS = ["<25%", "25-40%", "40-55%", "55-70%", "70-85%", "85-105%", "105-150%", "150%+"]


def summarize(path: str) -> dict[str, pd.DataFrame]:
    import pyarrow.parquet as pq

    df = pq.read_table(path, columns=COLS).to_pandas()
    for c in ["position", "street", "action", "site", "stakes", "date"]:
        df[c] = df[c].astype("category")
    df["cls"] = df["action"].astype(str).map(CLASS).astype("category")
    df["facing"] = np.where(df["to_call_bb"] > 0, "facing bet", "no bet")
    df["raises"] = df["raises_this_street"].clip(upper=3)
    eff = df["eff_stack_bb"].astype("float32")
    df["depth"] = pd.cut(eff, DEPTH_BINS, labels=DEPTH_LABELS, right=False)
    df["has_cards"] = df["hole_cards"].notna()
    seats = df["seat_count"]
    df["seats"] = seats.astype("float32").fillna(-1) if seats.notna().any() else -1.0
    g = lambda keys, **kw: df.groupby(keys, observed=True, dropna=False).size().rename("n").reset_index()  # noqa: E731

    agg = df[df["cls"] == "raise"].copy()
    agg["size_bin"] = pd.cut(agg["size_pct_pot"], SIZE_BINS, labels=SIZE_LABELS, right=False)
    agg["kind"] = np.where(agg["to_call_bb"] > 0, "raise", "bet")

    hands = df.groupby(["site", "stakes", "date"], observed=True)["hand_id"].nunique().rename("hands").reset_index()
    return {
        "site_stakes": g(["site", "stakes"]),
        "hands": hands,
        "street_action": g(["street", "action"]),
        "preflop_pos": df[df["street"] == "preflop"].groupby(["position", "raises", "cls"], observed=True).size().rename("n").reset_index(),
        "street_facing": g(["street", "facing", "cls"]),
        "depth": g(["street", "depth", "cls"]),
        "stakes_cls": g(["stakes", "street", "cls"]),
        "site_cls": g(["site", "cls"]),
        "seats": g(["site", "seats"]),
        "num_players": g(["num_players", "cls"]),
        "cards": g(["street", "action", "has_cards"]),
        "allin": g(["street", "cls", "is_allin"]),
        "sizes": agg.groupby(["street", "kind", "size_bin"], observed=True).size().rename("n").reset_index(),
        "missing": pd.DataFrame({"col": ["stack_bb", "eff_stack_bb", "size_pct_pot_on_raise"],
                                 "n_missing": [df["stack_bb"].isna().sum(), eff.isna().sum(),
                                               agg["size_pct_pot"].isna().sum()]}),
        "players": df.groupby(["site", "player"], observed=True).size().rename("n").reset_index(),
    }


def merge(parts: list[pd.DataFrame], key: str) -> pd.DataFrame:
    df = pd.concat(parts, ignore_index=True)
    val = "hands" if key == "hands" else ("n_missing" if key == "missing" else "n")
    keys = [c for c in df.columns if c != val]
    for c in keys:
        if df[c].dtype.name == "category":
            df[c] = df[c].astype(str)
    return df.groupby(keys, dropna=False)[val].sum().reset_index()


def pct_table(df: pd.DataFrame, index: list[str], col: str = "cls") -> pd.DataFrame:
    t = df.pivot_table(index=index, columns=col, values="n", aggfunc="sum", fill_value=0)
    tot = t.sum(axis=1)
    out = (t.div(tot, axis=0) * 100).round(1)
    out["rows"] = tot
    return out


def md(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    idx = df.index.names if any(df.index.names) else [""]
    head = [" / ".join(map(str, n)) if isinstance(n, tuple) else str(n) for n in idx] + [str(c) for c in df.columns]
    fmt = lambda v: f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)  # noqa: E731
    rows = []
    for key, vals in zip(df.index, df.itertuples(index=False)):
        key = key if isinstance(key, tuple) else (key,)
        rows.append("| " + " | ".join([str(k) for k in key] + [fmt(v) for v in vals]) + " |")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--output", default="reports/eda")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-files", type=int, default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.input}/*/*.parquet"))[: args.limit_files]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} files", flush=True)

    acc: dict[str, list[pd.DataFrame]] = {}
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(summarize, files, chunksize=4), 1):
            for k, v in res.items():
                acc.setdefault(k, []).append(v)
            if i % 400 == 0:  # fold partial results so lists stay short
                acc = {k: [merge(v, k)] for k, v in acc.items()}
                print(f"  {i}/{len(files)} | {time.time() - start:.0f}s", flush=True)
    R = {k: merge(v, k) for k, v in acc.items()}
    players = R.pop("players")
    for k, v in R.items():
        v.to_csv(out / f"{k}.csv", index=False)

    # ------------------------------------------------------------------ report
    L = ["# EDA: decisions_v2", "", f"{len(files)} files, generated by `scripts/eda.py`.", ""]
    ss = R["site_stakes"].pivot_table(index="site", columns="stakes", values="n", aggfunc="sum", fill_value=0)
    total = int(ss.values.sum())
    hands = R["hands"]
    L += [f"**{total:,} decisions, {int(hands['hands'].sum()):,} hands, "
          f"{len(players):,} (site, player) ids.**", ""]
    L += ["## Decisions (millions) by site x stakes", "", md((ss / 1e6).round(2)), ""]
    hs = hands.pivot_table(index="site", columns="stakes", values="hands", aggfunc="sum", fill_value=0)
    L += ["## Hands (millions) by site x stakes", "", md((hs / 1e6).round(2)), ""]
    hd = hands.groupby("date")["hands"].sum()
    L += ["## Hands per date (thousands)", "", md((hd / 1e3).round(0).to_frame()), ""]

    sa = R["street_action"].pivot_table(index="street", columns="action", values="n", aggfunc="sum", fill_value=0)
    sa = sa.reindex(["preflop", "flop", "turn", "river"])
    L += ["## Action share by street (%)", "", md((sa.div(sa.sum(axis=1), axis=0) * 100).round(1).assign(rows=sa.sum(axis=1))), ""]
    L += ["## Class share by street, facing a bet or not (%)", "", md(pct_table(R["street_facing"], ["street", "facing"])), ""]
    pp = R["preflop_pos"].copy()
    pp["raises"] = pp["raises"].astype(int).astype(str).replace({"3": "3+"})
    L += ["## Preflop class share by position x raises before (%)", "",
          md(pct_table(pp, ["raises", "position"])), ""]
    dep = R["depth"].copy()
    dep["depth"] = pd.Categorical(dep["depth"], DEPTH_LABELS + ["nan"], ordered=True)
    L += ["## Class share by effective stack depth (bb) and street (%)", "", md(pct_table(dep, ["street", "depth"])), ""]
    L += ["## Class share by stakes (all streets, %)", "",
          md(pct_table(R["stakes_cls"], ["stakes"])), ""]
    L += ["## Class share by site (%)", "", md(pct_table(R["site_cls"], ["site"])), ""]
    L += ["## Class share by players dealt in (%)", "", md(pct_table(R["num_players"], ["num_players"])), ""]
    seats = R["seats"].pivot_table(index="site", columns="seats", values="n", aggfunc="sum", fill_value=0)
    L += ["## seat_count by site (decisions; -1 = missing)", "", md(seats), ""]

    c = R["cards"].pivot_table(index=["street", "action"], columns="has_cards", values="n", aggfunc="sum", fill_value=0)
    c["pct_with_cards"] = (c.get(True, 0) / c.sum(axis=1) * 100).round(1)
    L += ["## Hole cards known (showdown) by street x action", "", md(c), ""]
    al = R["allin"].pivot_table(index=["street", "cls"], columns="is_allin", values="n", aggfunc="sum", fill_value=0)
    al["pct_allin"] = (al.get(True, 0) / al.sum(axis=1) * 100).round(2)
    L += ["## All-in rate by street x class", "", md(al), ""]
    sz = R["sizes"].copy()
    sz["size_bin"] = pd.Categorical(sz["size_bin"], SIZE_LABELS, ordered=True)
    L += ["## Bet/raise size (% of pot) by street (%)", "", md(pct_table(sz, ["street", "kind"], col="size_bin")), ""]
    L += ["## Missing values", "", md(R["missing"].set_index("col")), ""]

    pc = players["n"]
    q = pc.quantile([0.5, 0.9, 0.99]).round(0)
    L += ["## Decisions per (site, player)", "",
          f"median {q[0.5]:.0f}, p90 {q[0.9]:.0f}, p99 {q[0.99]:.0f}, max {pc.max():,}. "
          f"Players with >= 1,000 decisions: {(pc >= 1000).sum():,} "
          f"({pc[pc >= 1000].sum() / pc.sum() * 100:.1f}% of decisions). "
          f"Top 1% of players make {pc.nlargest(max(1, len(pc) // 100)).sum() / pc.sum() * 100:.1f}% of decisions.", ""]
    pc.describe().to_frame().to_csv(out / "players_summary.csv")

    (out / "summary.md").write_text("\n".join(L))
    print(f"Done in {time.time() - start:.0f}s -> {out / 'summary.md'}")


if __name__ == "__main__":
    main()
