"""Check heads-up position labelling against real data.

In heads-up NLH the button posts the small blind and acts FIRST preflop.
For every heads-up hand, run replay_hand and check that the first preflop
decision is labelled BTN/SB. Streams one file at a time (low memory).

    python scripts/check_headsup.py --input "data/raw/handhq/*" --workers 4
"""

from __future__ import annotations

import argparse
import glob
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.replay import replay_hand  # noqa: E402


def check_file(path: str) -> tuple[int, int, int]:
    """Returns (heads-up hands checked, violations, hands with no decision)."""
    from pokerkit import HandHistory

    warnings.filterwarnings("ignore")
    checked = bad = empty = 0
    with open(path, "rb") as f:
        for hh in HandHistory.load_all(f):
            if len(hh.starting_stacks) != 2:
                continue
            try:
                rows = replay_hand(list(hh.actions), hh.starting_stacks, hh.blinds_or_straddles, hh.antes)
            except Exception:
                continue
            if not rows:
                empty += 1
                continue
            checked += 1
            if rows[0]["position"] != "BTN/SB":
                bad += 1
    return checked, bad, empty


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-files", type=int, default=None, help="files per folder")
    args = ap.parse_args()

    files = []
    for folder in sorted(glob.glob(args.input)):
        fs = sorted(glob.glob(f"{folder}/**/*.phhs", recursive=True))
        files += fs[: args.limit_files] if args.limit_files else fs
    totals = [0, 0, 0]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for c, b, e in pool.map(check_file, files, chunksize=4):
            totals = [totals[0] + c, totals[1] + b, totals[2] + e]
    c, b, e = totals
    print(f"{len(files)} files | heads-up hands checked: {c:,} | first actor NOT labelled BTN/SB: {b:,} "
          f"({b / max(c, 1):.1%}) | skipped (no decisions): {e:,}")


if __name__ == "__main__":
    main()
