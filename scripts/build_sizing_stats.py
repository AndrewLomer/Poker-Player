"""Player bet-sizing tendencies from earlier hands only (poker_player.sizing.size_events).

    python scripts/build_sizing_stats.py --workers 3   (re-run to resume: complete folders are skipped)

Same time order as build_player_stats.py: each site x stakes folder is one timeline (player ids are per
folder), files in numeric order, hands in file order. Only the acting player's own tendencies are needed,
and an acting player always appears in the decision rows, so the raw .phhs files are not read. Rows are
kept only for (hand, player) pairs that bet or raised; a player's first bet/raise in a hand sees the stats
of their earlier hands. Shrunk toward the folder's population value on hands up to --cutoff. Writes

    data/processed/sizing_stats_v1/<folder>/<file>.parquet   (hand_id, player, SIZE_STATS)
    data/processed/sizing_stats_v1/summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_player_stats import file_num  # noqa: E402
from poker_player.sizing import SIZE_STATS, prior_size_stats, size_events, size_population  # noqa: E402

DEC_COLS = ["hand_id", "player", "street", "action", "raises_this_street", "amount_to_bb", "put_in_bb",
            "to_call_bb", "pot_bb", "is_allin", "date"]


def process_folder(folder: str, out_root: str, cutoff: str) -> dict:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(f"{folder}/*.parquet"), key=file_num)
    parts, sizes = [], []
    for f in files:
        dec = pq.read_table(f, columns=DEC_COLS).to_pandas()
        ev = size_events(dec)
        date = dec.groupby("hand_id", sort=False)["date"].first()
        ev["early"] = ev["hand_id"].map(date).to_numpy() <= cutoff
        parts.append(ev)
        sizes.append(len(ev))
    E = pd.concat(parts, ignore_index=True)       # time order: files by number, hands (and rows) in file order
    pop = size_population(E[E["early"]] if E["early"].any() else E)
    S = prior_size_stats(E, pop)
    out_dir = Path(out_root, Path(folder).name)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, n in zip(files, sizes):
        sl = slice(start, start + n)
        t = pd.DataFrame({"hand_id": E["hand_id"].to_numpy()[sl], "player": E["player"].to_numpy()[sl]})
        for c in SIZE_STATS:
            t[c] = S[c].to_numpy()[sl]
        t.to_parquet(out_dir / Path(f).name, index=False)
        start += n
    return {"folder": Path(folder).name, "files": len(files), "rows": len(E), "players": int(E["player"].nunique()),
            "pop": pop}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--output", default="data/processed/sizing_stats_v1")
    ap.add_argument("--cutoff", default="2009-07-18")
    ap.add_argument("--workers", type=int, default=3, help="each worker holds one whole folder in memory")
    ap.add_argument("--folders", default="*", help="folder glob, for testing")
    args = ap.parse_args()
    folders = sorted(glob.glob(f"{args.input}/{args.folders}"),
                     key=lambda d: -sum(p.stat().st_size for p in Path(d).glob("*.parquet")))
    done = [d for d in folders if len(list(Path(args.output, Path(d).name).glob("*.parquet")))
            == len(list(Path(d).glob("*.parquet")))]
    folders = [d for d in folders if d not in done]
    old = Path(args.output) / "summary.json"
    prev = {r["folder"]: r for r in json.loads(old.read_text())} if old.exists() else {}
    print(f"{len(folders)} folders -> {args.output} ({len(done)} already complete, skipped)", flush=True)
    t0, results = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(process_folder, folders, [args.output] * len(folders), [args.cutoff] * len(folders)):
            results.append(r)
            print(f"  {r['folder']}: {r['rows']:,} rows, {r['players']:,} players | "
                  + ", ".join(f"{k} {v:.3f}" for k, v in r["pop"].items()) + f" | {time.time() - t0:.0f}s", flush=True)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for d in done:  # keep summaries of folders finished by an earlier run
        if Path(d).name in prev:
            results.append(prev[Path(d).name])
    (Path(args.output) / "summary.json").write_text(json.dumps(results, indent=2))
    print("Done.")


if __name__ == "__main__":
    main()
