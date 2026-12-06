"""Compute main-model features once and store them on disk as float32 arrays.

    python scripts/build_features.py --workers 6

Reads data/processed/decisions_v2 (only the needed columns, a chunk of files
at a time, in a seeded random file order), assigns each row to train / val /
test (see train_main.py), drops the rest, and appends to

    data/processed/features_v3/{train,val,test}.X.f32   (rows x features, float32)
    data/processed/features_v3/{train,val,test}.y.i8    (0 fold, 1 call, 2 raise)
    data/processed/features_v3/meta.json                (columns, categories, row counts)

With --stats (default data/processed/player_stats_v1, from build_player_stats.py) the
player-tendency columns (PLAYER_FEATURES) are appended; --stats "" leaves them out.

Category columns are stored as their integer codes (NaN = missing). Because
files are shuffled, the first N train rows are a random sample of files, so
training can use a prefix.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPLITS = ["train", "val", "test"]


def load_features(files: list[str], cutoff: str, stats_dir: str = "", extra_cols: tuple[str, ...] = (),
                  row_filter=None):
    """Read decision files, assign splits, build features (player features need ALL rows of a file,
    so rows are filtered only afterwards).

    row_filter: optional function(df) -> bool mask, applied together with the split filter.
    Returns X (category columns as float codes, NaN = missing), y, split (0 train / 1 val / 2 test),
    the extra_cols of the kept rows, the category lists, and the number of rows read.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from poker_player.features import INPUT_COLUMNS, build_features, labels, player_bucket, player_features

    extra = [c for c in extra_cols if c not in INPUT_COLUMNS]
    cols = INPUT_COLUMNS + extra + (["hand_id"] if stats_dir and "hand_id" not in extra else [])
    tables, P = [], []
    for f in files:
        t = pq.read_table(f, columns=cols)
        if stats_dir:  # per file: opponents and fold order are within one file's hands
            dec = t.select(["hand_id", "player", "action"]).to_pandas()
            dec["hand_idx"] = dec["hand_id"].str.rsplit("/", n=1).str[1].astype("int32")
            dealt = pd.read_parquet(Path(stats_dir) / Path(f).parent.name / Path(f).name)
            P.append(player_features(dec, dealt))
            if "hand_id" not in extra:
                t = t.drop(["hand_id"])
        tables.append(t)
    t = pa.concat_tables(tables, promote_options="permissive")
    df = t.to_pandas()
    del t, tables
    if stats_dir:
        P = pd.concat(P, ignore_index=True)
    for c in ["player", "date", "position", "street", "board", "history", "site", "stakes", "action"]:
        df[c] = df[c].astype("category")
    n_read = len(df)

    bucket = player_bucket(df["player"]).to_numpy()
    late = (df["date"].astype(str) > cutoff).to_numpy()
    split = np.full(len(df), -1, dtype=np.int8)
    split[(bucket >= 20) & ~late] = 0
    split[(bucket >= 10) & (bucket < 20) & late] = 1
    split[(bucket < 10) & late] = 2
    keep = split >= 0
    if row_filter is not None:
        keep &= np.asarray(row_filter(df), dtype=bool)
    df = df[keep]
    split = split[keep]

    X = build_features(df)
    if stats_dir:
        P = P[keep]
        P.index = X.index
        X = pd.concat([X, P], axis=1)
    y = labels(df)
    cat_cols = [c for c in X.columns if X[c].dtype.name == "category"]
    cats = {c: list(X[c].cat.categories) for c in cat_cols}
    for c in cat_cols:
        codes = X[c].cat.codes.astype("float32")
        X[c] = codes.where(codes >= 0, np.nan)
    return X, y, split, df[list(extra_cols)].reset_index(drop=True), cats, n_read


def featurize(files: list[str], cutoff: str, stats_dir: str = "") -> dict:
    """Worker: files -> {split: (X float32, y int8)} plus column info."""
    X, y, split, _, cats, n_read = load_features(files, cutoff, stats_dir)
    arr = X.to_numpy(dtype=np.float32)
    out = {"columns": list(X.columns), "categories": cats, "n_read": n_read}
    for k, name in enumerate(SPLITS):
        m = split == k
        out[name] = (np.ascontiguousarray(arr[m]), y[m])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--output", default="data/processed/features_v4")
    ap.add_argument("--stats", default="data/processed/player_stats_v1", help='"" = no player features')
    ap.add_argument("--cutoff", default="2009-07-18")
    ap.add_argument("--chunk-files", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-files", type=int, default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.input}/*/*.parquet"))
    random.Random(args.seed).shuffle(files)
    if args.limit_files:
        files = files[: args.limit_files]
    chunks = [files[i: i + args.chunk_files] for i in range(0, len(files), args.chunk_files)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} files in {len(chunks)} chunks -> {out}", flush=True)

    handles = {s: (open(out / f"{s}.X.f32", "wb"), open(out / f"{s}.y.i8", "wb")) for s in SPLITS}
    counts = dict.fromkeys(SPLITS, 0)
    columns = categories = None
    n_read, start = 0, time.time()
    # map() keeps chunk order, so the on-disk row order follows the shuffled file order.
    # Bounded in-flight work: submit in waves so finished results don't pile up in RAM.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        wave = args.workers * 2
        for w in range(0, len(chunks), wave):
            for k, res in enumerate(pool.map(featurize, chunks[w: w + wave], [args.cutoff] * len(chunks[w: w + wave]),
                                              [args.stats] * len(chunks[w: w + wave]))):
                if columns is None:
                    columns, categories = res["columns"], res["categories"]
                assert res["columns"] == columns and res["categories"] == categories
                n_read += res["n_read"]
                for s in SPLITS:
                    X, y = res[s]
                    handles[s][0].write(X.tobytes())
                    handles[s][1].write(y.tobytes())
                    counts[s] += len(y)
            done = min(w + wave, len(chunks))
            print(f"  {done}/{len(chunks)} chunks | read {n_read:,} | train {counts['train']:,} "
                  f"val {counts['val']:,} test {counts['test']:,} | {time.time() - start:.0f}s", flush=True)
    for fx, fy in handles.values():
        fx.close()
        fy.close()

    (out / "meta.json").write_text(json.dumps({
        "columns": columns, "categories": categories, "rows": counts, "decisions_read": n_read,
        "cutoff": args.cutoff, "seed": args.seed, "files": len(files), "stats": args.stats,
    }, indent=2))
    print("Done.", counts)


if __name__ == "__main__":
    main()
