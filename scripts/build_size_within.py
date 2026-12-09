"""Real bet sizes inside each size bucket (task 1.2 follow-up): the API picks a bucket, this picks the amount.

    python scripts/build_size_within.py --files 400

The size models predict a bucket (e.g. 'raise 3.25x+'); the API used one fixed amount per bucket (4.0x), but real
raises in that bucket average ~4.8x with a long tail, so simulated postflop raises were too small (2.70x vs 3.10x).
This measures, on training rows only (player buckets 20-99, dates up to 2009-07-18; sampled decisions_v2 files from
every folder), the within-bucket value of every non-all-in bet / raise: the multiple of the bet faced (preflop and
postflop raises; 'min' buckets included) or the share of the pot (postflop bets), as 100 real values per bucket (the
values at quantiles 0.005, 0.015, ..., 0.995, so round sizes like 4x or pot keep their real frequency), per site x
bucket x street (flop / turn / river / preflop), falling back to site x bucket over all postflop streets, then to all
sites but iPoker (iPoker has no stacks, so its all-ins are not marked and inflate the big buckets) when a cell has
fewer than --min-rows rows. The API draws one of the 100 values in mode='sample' and uses the median in mode='argmax'
instead of fixed values; the 'min' buckets stay the legal minimum raise and all-in the whole stack.

Writes models/size_within_v1/{quantiles.json, report.md}.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.features import player_bucket  # noqa: E402
from poker_player.sizing import ALLIN, SIZE_CLASSES, size_bucket  # noqa: E402

COLS = ["player", "street", "action", "amount_to_bb", "put_in_bb", "to_call_bb", "pot_bb", "is_allin", "date", "site"]
TRAIN_END = "2009-07-18"
Q = (np.arange(100) + 0.5) / 100
MIN_BUCKETS = {"pre min (<=2x)", "raise min (<=2x)"}


def values(path: str) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=COLS)
    d = d[d["action"].isin(["bet", "raise"]) & ~d["is_allin"].astype(bool)]
    d = d[(d["date"].astype(str) <= TRAIN_END) & (player_bucket(d["player"]).to_numpy() >= 20)]
    if d.empty:
        return pd.DataFrame(columns=["bucket", "street", "site", "v"])
    street = d["street"].astype(str).to_numpy()
    pre = street == "preflop"
    amount, put_in, to_call, pot = (d[c].to_numpy(float) for c in ("amount_to_bb", "put_in_bb", "to_call_bb", "pot_bb"))
    b = size_bucket(pre, amount, put_in, to_call, pot, np.zeros(len(d), bool))
    level = amount - put_in + to_call
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(~pre & (to_call == 0), put_in / pot, amount / level)
    ok = (b >= 0) & np.isfinite(v)
    return pd.DataFrame({"bucket": b[ok], "street": street[ok], "site": d["site"].astype(str).to_numpy()[ok],
                         "v": v[ok].astype(np.float32)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--files", type=int, default=1200)
    ap.add_argument("--min-rows", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/size_within_v1")
    a = ap.parse_args()
    paths = sorted(glob.glob(str(ROOT / a.input / "*/*.parquet")))
    pick = np.random.default_rng(a.seed).choice(len(paths), min(a.files, len(paths)), replace=False)
    with ProcessPoolExecutor(a.workers) as ex:
        d = pd.concat(ex.map(values, [paths[i] for i in sorted(pick)], chunksize=4), ignore_index=True)
    d["bucket"] = d["bucket"].astype(int)

    d["cls"] = d["bucket"].map(lambda k: SIZE_CLASSES[k])
    d = d[(d["bucket"] != ALLIN) & ~d["cls"].isin(MIN_BUCKETS)]
    d["sg"] = np.where(d["street"] == "preflop", "preflop", "postflop")
    table: dict = {}
    for site_key, part in [("all", d[d["site"] != "IPN"])] + list(d.groupby("site")):
        for keys in (["cls", "street"], ["cls", "sg"]):
            for (cls, street), g in part.groupby(keys):
                if len(g) >= a.min_rows:
                    q = np.quantile(g["v"].to_numpy(float), Q, method="inverted_cdf")
                    table.setdefault(site_key, {}).setdefault(cls, {}).setdefault(street, [round(float(x), 4) for x in q])
    lines = [f"# Within-bucket sizes ({len(d):,} non-all-in bets/raises, training rows, {a.files} files)",
                        "", "Value: multiple of the bet faced (raises) or share of the pot (postflop bets). "
                        "Built by scripts/build_size_within.py.", "", "```"]
    rows = []
    for (cls, street), g in d[d["site"] != "IPN"].groupby(["cls", "street"]):
        v = g["v"].to_numpy(float)
        rows.append({"bucket": cls, "street": street, "n": len(g), "mean": v.mean(),
                     **{f"p{k}": np.quantile(v, k / 100, method="inverted_cdf") for k in (10, 50, 90)}})
    lines.append("All sites but iPoker:")
    lines.append(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    lines += ["```", "", "Mean by site (all streets):", "", "```"]
    lines.append(d.groupby(["cls", "site"])["v"].mean().unstack().to_string(float_format=lambda x: f"{x:.3f}"))
    lines += ["```", ""]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "quantiles.json").write_text(json.dumps({"values": len(Q), "min_rows": a.min_rows,
                                                         "table": table}))
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
