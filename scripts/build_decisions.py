"""Turn PHH hand histories into a table of decisions (one row per action).

Usage (from the project root, with the `poker` env active):

    # one stakes folder first
    python scripts/build_decisions.py --input "data/raw/handhq/FTP-*_1000NLH_OBFU" --limit-files 5

    # everything
    python scripts/build_decisions.py --input "data/raw/handhq/*" --workers 8

Writes one parquet file per input .phhs file to data/processed/decisions/<folder>/,
so a crashed or interrupted run can be restarted and it skips finished files.
Each row also carries date, time and seat_count (table size).
data/processed/decisions (v1) has wrong heads-up positions; use decisions_v2.
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.replay import replay_hand  # noqa: E402


def parse_folder(folder: str) -> dict:
    """'FTP-2009-07-01_2009-07-23_1000NLH_OBFU' -> site FTP, stakes 1000NLH."""
    parts = folder.split("_")
    site = folder.split("-")[0]
    stakes = next((p for p in parts if p.endswith("NLH")), None)
    return {"site": site, "stakes": stakes}


def process_file(path: str, out_dir: str) -> tuple[str, int, int, int]:
    """Replay every hand in one .phhs file. Returns (path, hands, rows, errors)."""
    import pandas as pd
    from pokerkit import HandHistory

    warnings.filterwarnings("ignore")
    src = Path(path)
    folder = src.parent.parent.name  # .../<site_stakes_folder>/<bb>/<file>.phhs
    meta = parse_folder(folder)
    out = Path(out_dir) / folder / (src.stem.replace(" ", "_") + ".parquet")
    if out.exists():
        return path, 0, 0, 0

    rows, hands, errors = [], 0, 0
    with open(src, "rb") as f:
        for k, hh in enumerate(HandHistory.load_all(f)):
            hands += 1
            try:
                hand_rows = replay_hand(
                    actions=list(hh.actions),
                    starting_stacks=hh.starting_stacks,
                    blinds_or_straddles=hh.blinds_or_straddles,
                    antes=hh.antes,
                    players=hh.players,
                    hand_id=f"{folder}/{src.stem}/{k}",
                )
            except Exception:
                errors += 1
                continue
            hand_meta = dict(meta)
            hand_meta["date"] = (
                f"{hh.year:04d}-{hh.month:02d}-{hh.day:02d}" if hh.year and hh.month and hh.day else None
            )
            hand_meta["time"] = str(hh.time) if hh.time is not None else None
            hand_meta["seat_count"] = hh.seat_count  # table size (6-max, 9-max, ...)
            for r in hand_rows:
                r.update(hand_meta)
            rows.extend(hand_rows)

    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_parquet(out, index=False)
    return path, hands, len(rows), errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help='folder glob, e.g. "data/raw/handhq/FTP-*_1000NLH_OBFU"')
    ap.add_argument("--output", default="data/processed/decisions_v2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-files", type=int, default=None, help="only process the first N files (for testing)")
    args = ap.parse_args()

    files = sorted(
        f for folder in glob.glob(args.input) for f in glob.glob(f"{folder}/**/*.phhs", recursive=True)
    )
    if args.limit_files:
        files = files[: args.limit_files]
    if not files:
        sys.exit(f"No .phhs files under {args.input!r} - check the path (run from the project root).")
    print(f"{len(files)} files -> {args.output}")

    totals = [0, 0, 0]
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_file, f, args.output) for f in files]
        for n, fut in enumerate(as_completed(futures), 1):
            _, hands, rows, errors = fut.result()
            totals = [totals[0] + hands, totals[1] + rows, totals[2] + errors]
            if n % 50 == 0 or n == len(files):
                print(f"  {n}/{len(files)} files | {totals[0]:,} hands | {totals[1]:,} decisions "
                      f"| {totals[2]:,} bad hands | {time.time() - start:.0f}s", flush=True)
    print("Done.")


if __name__ == "__main__":
    main()
