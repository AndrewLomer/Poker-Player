"""Player-tendency stats from earlier hands only, for every (hand, player) dealt in.

    python scripts/build_player_stats.py --workers 6

Time order: player ids are obfuscated per site x stakes folder (they never repeat across folders),
so each folder is one timeline: files in numeric order (_<n>-OBFUSCATED; dates checked to be
non-decreasing), then hands in file order. Timestamps are not used (iPoker's are unreliable).

For each folder: count events per (hand, player) from decisions_v2 (poker_player.features.hand_events),
add every dealt player from the raw .phhs `players = [...]` line (so a BB who never acts in a walk is
known), take running sums per player EXCLUDING the current hand, and shrink toward the folder's
population rate measured on hands up to --cutoff. Writes

    data/processed/player_stats_v1/<folder>/<file>.parquet   (hand_idx, player, PLAYER_STATS)
    data/processed/player_stats_v1/summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.features import (  # noqa: E402
    EVENT_COLS,
    PLAYER_STATS,
    hand_events,
    population_rates,
    prior_stats,
)

DEC_COLS = ["hand_id", "player", "position", "street", "action", "raises_this_street", "to_call_bb",
            "is_preflop_aggressor", "num_players", "date"]
PLAYERS_RE = re.compile(r"^players = \[(.*)\]\s*$", re.M)
NAME_RE = re.compile(r"'([^']*)'")


def file_num(path: str) -> int:
    return int(re.search(r"_(\d+)-OBFUSCATED", Path(path).name).group(1))


def raw_players(path: Path) -> list[list[str]]:
    """Players of each hand, in file order (= the k in decisions' hand_id)."""
    return [NAME_RE.findall(m) for m in PLAYERS_RE.findall(path.read_text())]


def process_folder(folder: str, raw_root: str, out_root: str, cutoff: str) -> dict:
    import pyarrow.parquet as pq

    name = Path(folder).name
    raw = {p.stem.replace(" ", "_"): p for p in Path(raw_root, name).glob("*/*.phhs")}
    files = sorted(glob.glob(f"{folder}/*.parquet"), key=file_num)
    codes: dict[str, int] = {}
    parts, meta, n_mismatch, prev_last_date, date_backsteps = [], [], 0, "", 0
    for fi, f in enumerate(files):
        dec = pq.read_table(f, columns=DEC_COLS).to_pandas()
        dec["hand_idx"] = dec["hand_id"].str.rsplit("/", n=1).str[1].astype(np.int32)
        dates = dec.groupby("hand_idx", sort=False)["date"].first()
        if dates.iloc[0] < prev_last_date:
            date_backsteps += 1
        prev_last_date = dates.iloc[-1]

        players = raw_players(raw[Path(f).stem])
        hands = dates.index.to_numpy()
        n_dealt = np.array([len(players[h]) for h in hands])
        n_mismatch += int((n_dealt != dec.groupby("hand_idx", sort=False)["num_players"].first().to_numpy()).sum())
        dealt = pd.DataFrame({"hand_idx": np.repeat(hands, n_dealt).astype(np.int32),
                              "player": [p for h in hands for p in players[h]]})
        ev = hand_events(dec)
        dealt = dealt.merge(ev, on=["hand_idx", "player"], how="left")
        dealt[EVENT_COLS] = dealt[EVENT_COLS].fillna(0).astype(np.int16)
        dealt["pcode"] = np.fromiter((codes.setdefault(p, len(codes)) for p in dealt["player"]),
                                     dtype=np.int32, count=len(dealt))
        dealt["early"] = dealt["hand_idx"].map(dates).to_numpy() <= cutoff
        meta.append((f, len(dealt)))
        parts.append(dealt.drop(columns="player"))

    E = pd.concat(parts, ignore_index=True)  # already in time order: files by number, hands by index
    del parts
    pop = population_rates(E[E["early"]] if E["early"].any() else E)
    S = prior_stats(E.rename(columns={"pcode": "player"}), pop)
    names = np.array(list(codes), dtype=object)

    out_dir = Path(out_root, name)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    for f, n in meta:
        sl = slice(start, start + n)
        t = pd.DataFrame({"hand_idx": E["hand_idx"].to_numpy()[sl], "player": names[E["pcode"].to_numpy()[sl]]})
        for c in PLAYER_STATS:
            t[c] = S[c].to_numpy()[sl]
        t.to_parquet(out_dir / Path(f).name, index=False)
        start += n
    return {"folder": name, "files": len(files), "dealt_rows": len(E), "players": len(codes),
            "num_players_mismatch_hands": n_mismatch, "file_date_backsteps": date_backsteps, "pop": pop}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/processed/decisions_v2")
    ap.add_argument("--raw", default="data/raw/handhq")
    ap.add_argument("--output", default="data/processed/player_stats_v1")
    ap.add_argument("--cutoff", default="2009-07-18")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--folders", default="*", help="folder glob, for testing")
    args = ap.parse_args()

    folders = sorted(glob.glob(f"{args.input}/{args.folders}"),
                     key=lambda d: -sum(p.stat().st_size for p in Path(d).glob("*.parquet")))  # biggest first
    print(f"{len(folders)} folders -> {args.output}", flush=True)
    t0, results = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_folder, d, args.raw, args.output, args.cutoff) for d in folders]
        for fut in futs:
            r = fut.result()
            results.append(r)
            print(f"  {r['folder']}: {r['dealt_rows']:,} rows, {r['players']:,} players, "
                  f"mismatch {r['num_players_mismatch_hands']}, date backsteps {r['file_date_backsteps']} "
                  f"| {time.time() - t0:.0f}s", flush=True)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    (Path(args.output) / "summary.json").write_text(json.dumps(results, indent=2))
    print("Done.")


if __name__ == "__main__":
    main()
