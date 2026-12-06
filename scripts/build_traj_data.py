"""Whole-hand trajectories for the latent-card policy (every decision of one player in one hand, all streets).

    python scripts/build_traj_data.py --sites ABS ONG PTY --limit-files 600 --output data/processed/traj_v1

Why: on ABS, ONG and PTY a player's cards are shown iff the hand reaches showdown with them in it (99.5-100%), which
follows from the public action sequence, so hidden cards are missing at random GIVEN THE WHOLE HAND and the plain
likelihood sum_c prior(c) prod_t pi(a_t | c, x_t) is valid (no shown-rate model). FTP/IPN (river mucks) and PS (~75%
shown at showdown) break this and are not used by default.
Cards are recorded only for players who reached showdown; voluntary shows without showdown count as hidden.

Writes per split (train/val/test; same player x date splits as build_features.py):
    {split}.X.f32       decisions x features (features_v4 columns), grouped by trajectory, in action order
    {split}.y.i8        0 fold, 1 check/call, 2 bet/raise
    {split}.board.i8    decisions x 5 board card ids at the decision (poker_player.combos; -1 = not dealt)
    {split}.start.i64   n_traj + 1 offsets into the decision arrays
    {split}.combo.i16   per trajectory: hole-card combo 0-1325 (poker_player.combos), -1 = hidden
    {split}.dead.i64    per trajectory: bitmask of other players' showdown cards (removed from the prior)
    meta.json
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
sys.path.insert(0, str(ROOT / "scripts"))

SPLITS = ["train", "val", "test"]


def hand_info(files: list[str]):
    """From ALL rows (any split): per (hand, player) showdown flag and shown cards; per hand all showdown cards."""
    import pandas as pd

    df = pd.concat([pd.read_parquet(f, columns=["hand_id", "player", "action", "hole_cards"]) for f in files],
                   ignore_index=True)
    df["fold"] = df["action"].eq("fold")
    g = df.groupby(["hand_id", "player"], sort=False).agg(folded=("fold", "any"), hole=("hole_cards", "first"))
    alive = (~g["folded"]).groupby(level=0).transform("sum")
    g["sd"] = ~g["folded"] & (alive >= 2)
    known = g["hole"].notna() & ~g["hole"].astype(str).str.contains("?", regex=False)
    g["cards"] = np.where(g["sd"] & known, g["hole"], None)
    return g[["cards"]]


def bitmask(cards: list[str]) -> int:
    from poker_player.combos import card_ids

    m = 0
    for c in cards:
        for i in card_ids(c):
            m |= 1 << i
    return m


def work(files: list[str], cutoff: str, stats_dir: str) -> dict:
    import pandas as pd

    from build_features import load_features
    from poker_player.combos import card_ids, combo_index

    X, y, split, extra, cats, n_read = load_features(files, cutoff, stats_dir,
                                                     extra_cols=("hand_id", "player", "board"))
    info = hand_info(files)
    hand = extra["hand_id"].astype(str).to_numpy()
    player = extra["player"].astype(str).to_numpy()
    key = pd.MultiIndex.from_arrays([hand, player])
    cards = info["cards"].reindex(key).to_numpy()
    # other players' showdown cards per hand
    sd = info["cards"].dropna()
    by_hand = sd.groupby(level=0).apply(list).to_dict()

    # group rows into trajectories: stable sort by first appearance of (hand, player)
    codes, uniq = pd.factorize(pd.Series(hand) + "|" + pd.Series(player))
    order = np.argsort(codes, kind="stable")
    arr = X.to_numpy(dtype=np.float32)[order]
    yy = np.asarray(y, np.int8)[order]
    sp = np.asarray(split)[order]
    codes = codes[order]
    boards = extra["board"].astype(object).to_numpy()[order]
    cards, hand = cards[order], hand[order]
    B = np.full((len(order), 5), -1, np.int8)
    for i, b in enumerate(boards):
        if isinstance(b, str) and b:
            ids = card_ids(b)
            B[i, :len(ids)] = ids
    first = np.r_[True, codes[1:] != codes[:-1]]
    starts = np.flatnonzero(first)
    out = {"columns": list(X.columns), "categories": cats, "n_read": n_read}
    for k, name in enumerate(SPLITS):
        tr = starts[sp[starts] == k]
        ends = np.r_[starts[1:], len(codes)][sp[starts] == k]
        idx = np.concatenate([np.arange(a, b) for a, b in zip(tr, ends)]) if len(tr) else np.zeros(0, np.int64)
        lens = ends - tr
        combo = np.array([combo_index(cards[a]) if isinstance(cards[a], str) else -1 for a in tr], np.int16)
        dead = np.array([bitmask([c for c in by_hand.get(hand[a], []) if c != cards[a]]) for a in tr],
                        dtype=np.uint64).view(np.int64)
        out[name] = {"X": np.ascontiguousarray(arr[idx]), "y": yy[idx], "board": B[idx], "len": lens.astype(np.int64),
                     "combo": combo, "dead": dead}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--output", default="data/processed/traj_v1")
    ap.add_argument("--stats", default="data/processed/player_stats_v1")
    ap.add_argument("--sites", nargs="+", default=["ABS", "ONG", "PTY"])
    ap.add_argument("--cutoff", default="2009-07-18")
    ap.add_argument("--chunk-files", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-files", type=int, default=None)
    args = ap.parse_args()

    files = sorted(f for s in args.sites for f in glob.glob(f"{args.input}/{s}-*/*.parquet"))
    random.Random(args.seed).shuffle(files)
    files = files[: args.limit_files]
    chunks = [files[i: i + args.chunk_files] for i in range(0, len(files), args.chunk_files)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dec_kinds = {"X": "X.f32", "y": "y.i8", "board": "board.i8"}
    traj_kinds = {"combo": "combo.i16", "dead": "dead.i64"}
    handles = {s: {k: open(out / f"{s}.{e}", "wb") for k, e in {**dec_kinds, **traj_kinds}.items()} for s in SPLITS}
    lens = {s: [] for s in SPLITS}
    columns = categories = None
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        wave = args.workers * 2
        for w in range(0, len(chunks), wave):
            batch = chunks[w: w + wave]
            for res in pool.map(work, batch, [args.cutoff] * len(batch), [args.stats] * len(batch)):
                columns, categories = columns or res["columns"], categories or res["categories"]
                assert res["columns"] == columns and res["categories"] == categories
                for s in SPLITS:
                    for k, h in handles[s].items():
                        h.write(res[s][k].tobytes())
                    lens[s].append(res[s]["len"])
            n = {s: (len(np.concatenate(lens[s])) if lens[s] else 0) for s in SPLITS}
            print(f"  {min(w + wave, len(chunks))}/{len(chunks)} chunks | trajectories {n} | {time.time() - t0:.0f}s",
                  flush=True)
    for hs in handles.values():
        for h in hs.values():
            h.close()
    rows, trajs = {}, {}
    for s in SPLITS:
        L = np.concatenate(lens[s]) if lens[s] else np.zeros(0, np.int64)
        np.r_[0, np.cumsum(L)].astype(np.int64).tofile(out / f"{s}.start.i64")
        rows[s], trajs[s] = int(L.sum()), int(len(L))
    (out / "meta.json").write_text(json.dumps({
        "columns": columns, "categories": categories, "rows": rows, "trajectories": trajs, "cutoff": args.cutoff,
        "seed": args.seed, "files": len(files), "sites": args.sites, "stats": args.stats,
        "y": ["fold", "check/call", "bet/raise"]}, indent=2))
    print("Done.", rows, trajs)


if __name__ == "__main__":
    main()
