"""How round real bet / raise amounts are, so the API's sampled amounts can be rounded the same way.

    python scripts/build_size_rounding.py --files 20

The API draws a size bucket and then a real within-bucket size (a multiple of the bet faced, or a share of the
pot), which gives amounts like 4.6 bb or 13.37 bb. Real players mostly type or click round amounts: 70-80% of
non-all-in bets and raises are a whole number of big blinds, ~15% a half, the rest finer; PokerStars 93% whole,
Party 69%, and less round as amounts grow. This measures, on training rows only (player buckets 20-99, dates up to
2009-07-18; --files decisions_v2 files per folder), for each site x street type (preflop / postflop) x amount band
(bb: <=5, <=10, <=20, <=50, more), the share of amounts whose roundest grid is 5 bb, 1 bb, 0.5 bb, 0.1 bb or none.
In mode='sample' the API draws a grid with these shares and snaps the amount to it (poker_player.predict).

Writes poker_player/size_rounding.json (small; shipped with the code).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.features import player_bucket  # noqa: E402

TRAIN_END = "2009-07-18"
STEPS = [5.0, 1.0, 0.5, 0.1]                     # bb, coarsest first; "none" = finer than 0.1 bb
BANDS = [5.0, 10.0, 20.0, 50.0]                  # upper edges in bb; the last band is open


def on_grid(v: np.ndarray, step: float) -> np.ndarray:
    return np.abs(v / step - np.round(v / step)) < 1e-6


def roundest(v: np.ndarray) -> np.ndarray:
    """Index into STEPS of the coarsest grid each amount (bb) lies on; len(STEPS) = none."""
    out = np.full(len(v), len(STEPS), np.int8)
    for j in range(len(STEPS) - 1, -1, -1):
        out[on_grid(v, STEPS[j])] = j
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", type=int, default=20, help="decisions_v2 files per folder")
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--min-rows", type=int, default=300, help="fewer rows: use the cell pooled over sites")
    ap.add_argument("--out", default="poker_player/size_rounding.json")
    a = ap.parse_args()
    parts = []
    for folder in sorted(glob.glob(str(ROOT / a.input / "*"))):
        fs = sorted(glob.glob(folder + "/*.parquet"))
        random.Random(0).shuffle(fs)
        for f in fs[:a.files]:
            d = pd.read_parquet(f, columns=["player", "street", "action", "amount_to_bb", "is_allin", "date", "site"])
            d = d[d["action"].isin(["bet", "raise"]) & ~d["is_allin"].astype(bool) & (d["amount_to_bb"] > 0)]
            d = d[(player_bucket(d["player"]).to_numpy() >= 20) & (d["date"].astype(str) <= TRAIN_END)]
            parts.append(d[["street", "amount_to_bb", "site"]].assign(site=d["site"].astype(str)))
    D = pd.concat(parts, ignore_index=True)
    v = D["amount_to_bb"].to_numpy(float)
    D["grid"] = roundest(v)
    D["kind"] = np.where(D["street"].astype(str) == "preflop", "preflop", "postflop")
    D["band"] = np.searchsorted(BANDS, v, side="left")
    table, counts = {}, {}
    for site_key, g in [("all", D[D["site"] != "IPN"])] + list(D.groupby("site")):
        for (kind, band), h in g.groupby(["kind", "band"]):
            counts.setdefault(site_key, {}).setdefault(kind, {})[int(band)] = len(h)
            if len(h) < a.min_rows and site_key != "all":
                continue
            share = np.bincount(h["grid"], minlength=len(STEPS) + 1) / len(h)
            table.setdefault(site_key, {}).setdefault(kind, {})[int(band)] = [round(float(x), 4) for x in share]
    out = {"steps": STEPS, "bands": BANDS, "train_end": TRAIN_END, "files_per_folder": a.files, "rows": len(D),
           "doc": "share[site][preflop|postflop][band] = P(coarsest grid = 5, 1, 0.5, 0.1 bb, none); band = number "
                  "of BANDS edges below the amount; 'all' = every site but iPoker, the fallback",
           "share": table, "rows_per_cell": counts}
    (ROOT / a.out).write_text(json.dumps(out, indent=1))
    print(f"{len(D):,} rows -> {a.out}")
    for site_key in table:
        for kind in ("preflop", "postflop"):
            cells = table[site_key].get(kind, {})
            print(f"{site_key:4} {kind:8} " + "  ".join(
                f"b{b}: whole+ {s[0] + s[1]:.2f} half {s[2]:.2f}" for b, s in sorted(cells.items())))


if __name__ == "__main__":
    main()
