"""Preflop decisions with known hole cards, for the card model.

    python scripts/build_card_data.py --workers 6

Same features, splits and file order as build_features.py (features_v3 columns), but only
preflop rows whose hole cards are known (shown at showdown). Writes to data/processed/cards_v1/:

    {split}.X.f32     rows x features (features_v3 columns)
    {split}.cls.i16   hand class 0-168 (poker_player.cards); -1 = not shown (--mode all only)
    {split}.act.i8    0 check, 1 call, 2 raise (bet)
    {split}.allin.i8  1 if this action put the player all in
    {split}.y.i8      main-model label (0 fold, 1 call/check, 2 raise)
    {split}.size.i8   --mode sizing only: bet-size bucket (poker_player.sizing.SIZE_CLASSES)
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


def preflop_with_cards(df):
    return (df["street"].astype(str) == "preflop").to_numpy() & df["hole_cards"].notna().to_numpy()


def preflop_not_fold(df):
    return (df["street"].astype(str) == "preflop").to_numpy() & (df["action"].astype(str) != "fold").to_numpy()


def preflop_all(df):
    return (df["street"].astype(str) == "preflop").to_numpy()


def bets_and_raises(df):
    return df["action"].astype(str).isin(["bet", "raise"]).to_numpy()


FILTERS = {"shown": preflop_with_cards, "all": preflop_not_fold, "preflop": preflop_all, "sizing": bets_and_raises}


def join_size_stats(files: list[str], size_stats: str, hand_id, player) -> pd.DataFrame:  # noqa: F821 (pandas is imported lazily)
    """Hero sizing tendencies (sizing_stats_v1, earlier hands only) for each bet/raise row."""
    import pandas as pd

    from poker_player.sizing import SIZE_FEATURES, SIZE_STATS

    S = pd.concat([pd.read_parquet(Path(size_stats) / Path(f).parent.name / Path(f).name) for f in files],
                  ignore_index=True)
    rows = pd.DataFrame({"hand_id": pd.Series(hand_id).astype(str).to_numpy(),
                         "player": pd.Series(player).astype(str).to_numpy()})
    J = rows.merge(S, on=["hand_id", "player"], how="left", validate="many_to_one")
    assert len(J) == len(rows) and J[SIZE_STATS[0]].notna().all(), "every bet/raise row must have sizing stats"
    return J[SIZE_STATS].set_axis(SIZE_FEATURES, axis=1).astype(np.float32)


def work(files: list[str], cutoff: str, stats_dir: str, mode: str = "shown", size_stats: str = "",
         hand_strength: bool = False) -> dict:
    from build_features import load_features

    from poker_player.cards import hand_classes

    sizing = ("amount_to_bb", "put_in_bb", "hand_id", "player") if mode == "sizing" else ()
    if hand_strength:
        sizing += ("board",)
    X, y, split, extra, cats, n_read = load_features(
        files, cutoff, stats_dir, extra_cols=("hole_cards", "is_allin") + sizing, row_filter=FILTERS[mode])
    cls = hand_classes(extra["hole_cards"].tolist())
    if mode == "sizing" and size_stats:
        import pandas as pd
        J = join_size_stats(files, size_stats, extra["hand_id"], extra["player"])
        J.index = X.index
        X = pd.concat([X, J], axis=1)
    if hand_strength:  # postflop hand strength (poker_player.handstrength); NaN when cards are hidden or preflop
        import pandas as pd

        from poker_player.handstrength import HS_COLS, hand_feature_matrix
        H = hand_feature_matrix(extra["hole_cards"].astype(object).tolist(), extra["board"].astype(object).tolist())
        X = pd.concat([X, pd.DataFrame(H, columns=HS_COLS, index=X.index)], axis=1)
    out = {"columns": list(X.columns), "categories": cats, "n_read": n_read}
    arr = X.to_numpy(dtype=np.float32)
    facing = X["facing_bet"].to_numpy() > 0
    act = np.where(y == 2, 2, np.where(facing, 1, 0)).astype(np.int8)  # call/check from facing_bet
    allin = extra["is_allin"].to_numpy(dtype=bool).astype(np.int8)
    # shown: folds with shown cards are too rare (0.01%) to model here. all: every non-fold row, cls -1 = hidden
    # preflop: every preflop row incl. folds (shown folds, 0.01%, are marked hidden: cls -1)
    if mode == "preflop":
        cls = np.where(y == 0, -1, cls).astype(np.int16)
    ok = (cls >= 0) & (y > 0) if mode == "shown" else (y > 0) if mode == "all" else np.ones(len(y), bool)
    if mode == "sizing":
        from poker_player.sizing import size_bucket
        # raw stacks: iPoker all-ins are known (only all-in players have a stack there), so is_allin is fine
        size = size_bucket(X["street"].to_numpy() == 0, extra["amount_to_bb"].to_numpy(), extra["put_in_bb"].to_numpy(),
                           X["to_call_bb"].to_numpy(), X["pot_bb"].to_numpy(), allin)
        ok = size >= 0
    for k, name in enumerate(SPLITS):
        m = (split == k) & ok
        out[name] = {"X": np.ascontiguousarray(arr[m]), "cls": cls[m], "act": act[m], "allin": allin[m], "y": y[m]}
        if mode == "sizing":
            out[name]["size"] = size[m]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--output", default="data/processed/cards_v2")
    ap.add_argument("--stats", default="data/processed/player_stats_v1")
    ap.add_argument("--cutoff", default="2009-07-18")
    ap.add_argument("--chunk-files", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-files", type=int, default=None)
    ap.add_argument("--mode", choices=["shown", "all", "preflop", "sizing"], default="shown",
                    help="all = every preflop non-fold row, shown or not (shown-rate model); "
                         "preflop = every preflop row incl. folds (policy model); "
                         "sizing = every bet/raise on all streets + size bucket (poker_player.sizing)")
    ap.add_argument("--hand-strength", action="store_true",
                    help="add postflop hand-strength columns (poker_player.handstrength.HS_COLS)")
    ap.add_argument("--size-stats", default="", help="--mode sizing: add hero sizing tendencies from this dir "
                                                     "(e.g. data/processed/sizing_stats_v1)")
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.input}/*/*.parquet"))
    random.Random(args.seed).shuffle(files)
    files = files[: args.limit_files]
    chunks = [files[i: i + args.chunk_files] for i in range(0, len(files), args.chunk_files)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    kinds = {"X": "X.f32", "cls": "cls.i16", "act": "act.i8", "allin": "allin.i8", "y": "y.i8"}
    if args.mode == "sizing":
        kinds["size"] = "size.i8"
    handles = {s: {k: open(out / f"{s}.{ext}", "wb") for k, ext in kinds.items()} for s in SPLITS}
    counts = dict.fromkeys(SPLITS, 0)
    columns = categories = None
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        wave = args.workers * 2
        for w in range(0, len(chunks), wave):
            batch = chunks[w: w + wave]
            for res in pool.map(work, batch, [args.cutoff] * len(batch), [args.stats] * len(batch),
                                [args.mode] * len(batch), [args.size_stats] * len(batch),
                                [args.hand_strength] * len(batch)):
                columns, categories = columns or res["columns"], categories or res["categories"]
                assert res["columns"] == columns and res["categories"] == categories
                for s in SPLITS:
                    for k, h in handles[s].items():
                        h.write(res[s][k].tobytes())
                    counts[s] += len(res[s]["cls"])
            print(f"  {min(w + wave, len(chunks))}/{len(chunks)} chunks | {counts} | {time.time() - t0:.0f}s", flush=True)
    for hs in handles.values():
        for h in hs.values():
            h.close()
    (out / "meta.json").write_text(json.dumps({
        "columns": columns, "categories": categories, "rows": counts, "cutoff": args.cutoff,
        "seed": args.seed, "files": len(files), "stats": args.stats, "act": ["check", "call", "raise"], "mode": args.mode,
        "size_stats": args.size_stats, "hand_strength": args.hand_strength,
    }, indent=2))
    print("Done.", counts)


if __name__ == "__main__":
    main()
