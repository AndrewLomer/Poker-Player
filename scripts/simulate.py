"""Bot-vs-bot cash-game simulation (task 10.1): do model players, playing whole hands against each other, end up
with the same tendencies as the real players they imitate?

    python scripts/simulate.py --site PS --stakes 100NLH --players 6 --hands 100000 --out reports/sim/ps_100nl
    python scripts/simulate.py --hands 5000 --out reports/sim/quick           # a few minutes

How it plays: poker_player/sim.py (real cards, the API with hero cards on every decision, stats fed back after each
hand, stacks topped up to --stack-bb every hand). The first --burn-in hands of each table are played but left out of
the metrics (players start with no history).

Real reference: hands from data/processed/decisions_v2 for the same site x stakes with the same number of players dealt
(--real-files files sampled; for PS/FTP also the same table size). Real stacks vary (median ~100 bb, many short), the
simulation's do not; real rows include every player type, the simulation has one model.

Writes to --out: report.md, summary.json, decisions.parquet (simulated decision rows, as decisions_v2), hands.phhs (all
simulated hands, hole cards shown), hands.parquet (per hand: players, cards, actions, chips won).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.sim import SEAT_COUNT_SITES, STAT_ROW_COLS, phh, simulate, table_stats, win_rates  # noqa: E402

COLS = STAT_ROW_COLS + ["num_players", "seat_count"]


def real_rows(site: str, stakes: str, n: int, files: int, seed: int) -> pd.DataFrame:
    folders = [f for f in glob.glob(str(ROOT / "data/processed/decisions_v2/*"))
               if Path(f).name.startswith(f"{site}-") and f"_{stakes}_" in Path(f).name]
    paths = sorted(p for f in folders for p in glob.glob(f"{f}/*.parquet"))
    if not paths:
        raise SystemExit(f"no decisions_v2 files for {site} {stakes}")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(paths), min(files, len(paths)), replace=False)
    d = pd.concat([pd.read_parquet(paths[i], columns=COLS) for i in sorted(pick)], ignore_index=True)
    keep = d["num_players"] == n
    if site in SEAT_COUNT_SITES:
        keep &= d["seat_count"] == n
    return d[keep]


def flat(s: dict) -> dict:
    out = {}
    for k in ("stats", "sizing", "flow"):
        out.update({f"{k}: {m}": v for m, v in s[k].items()})
    for ctx, row in s["actions"].items():
        out.update({f"actions {ctx}: {a}": v for a, v in row.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="PS")
    ap.add_argument("--stakes", default="100NLH")
    ap.add_argument("--players", type=int, default=6)
    ap.add_argument("--hands", type=int, default=100_000)
    ap.add_argument("--tables", type=int, default=128, help="tables played at once (batch size per step)")
    ap.add_argument("--stack-bb", type=float, default=100)
    ap.add_argument("--burn-in", type=int, default=100, help="first hands per table left out of the metrics")
    ap.add_argument("--min-hands", type=int, default=200, help="players in the per-player spread need this many")
    ap.add_argument("--real-files", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from poker_player.predict import Predictor

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P = Predictor()
    hands, rows, done = [], [], [0]
    last = [t0]

    def progress(_):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            print(f"{len(hands):,}/{a.hands:,} hands | {len(rows):,} decisions | {time.time() - t0:.0f}s", flush=True)

    with open(out / "hands.phhs", "w") as f:
        for h, r in simulate(P, a.site, a.stakes, a.players, a.hands, a.tables, a.stack_bb, a.seed, on_step=progress):
            hands.append(h)
            rows += r
            f.write(phh(h, a.site, a.stakes, len(hands)) + "\n")
    sim_min = (time.time() - t0) / 60
    mism = sum(max((h["mismatches"] for h in hands if h["table"] == t), default=0) for t in range(a.tables))
    print(f"simulated {len(hands):,} hands, {len(rows):,} decisions in {sim_min:.1f} min", flush=True)
    dec = pd.DataFrame(rows)
    dec.drop(columns=["hole_cards"], errors="ignore").to_parquet(out / "decisions.parquet")
    pd.DataFrame(hands).to_parquet(out / "hands.parquet")

    used = dec[dec["hand_no"] > a.burn_in]
    used_hands = [h for h in hands if h["hand_no"] > a.burn_in]
    sim = table_stats(used, a.min_hands)
    real = table_stats(real_rows(a.site, a.stakes, a.players, a.real_files, a.seed), a.min_hands)
    fs, fr = flat(sim), flat(real)
    comp = pd.DataFrame({"sim": fs, "real": pd.Series(fr)}).reindex(list(fs) + [k for k in fr if k not in fs])
    comp["sim - real"] = comp["sim"] - comp["real"]
    comp["ratio"] = comp["sim"] / comp["real"]
    rank = comp[(comp["real"].abs() >= 0.01) & ~comp.index.str.contains("not facing: fold")]   # API never folds free
    big = comp.loc[rank["ratio"].sub(1).abs().sort_values(ascending=False).index].head(10)
    wr = win_rates(used_hands)
    spread = pd.DataFrame({f"{who} {m}": v for who, s in (("sim", sim), ("real", real))
                           for m, v in s["player spread"].items()}).T

    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    lines = [f"# Simulation: {a.site} {a.stakes}, {a.players} model players per table", "",
             f"{len(hands):,} hands on {a.tables} tables ({len(rows):,} decisions, {sim_min:.0f} min), stacks "
             f"{a.stack_bb:g} bb every hand, seed {a.seed}. Metrics on {sim['hands']:,} hands (first {a.burn_in} "
             f"per table left out). Real: {real['hands']:,} hands with {a.players} players dealt from "
             f"{a.real_files} sampled decisions_v2 files (real stacks vary). Raises the table could not play (made calls): "
             f"{mism}. Built by scripts/simulate.py.", "",
             "Stats are pooled over player-hands (made / opportunities), as the population values in training.", "",
             "## Largest relative gaps", "", "```", big.to_string(float_format=fmt), "```", "",
             "## All metrics", "", "```", comp.to_string(float_format=fmt), "```", "",
             f"## Per-player spread (players with >= {a.min_hands} hands)", "",
             "Real players differ from each other; the model players are one model whose only individual input is "
             "their own history.", "", "```", spread.to_string(float_format=fmt), "```", "",
             "## Win rate by position (simulation; zero-sum, no rake)", "", "```", wr.to_string(float_format=fmt),
             "```", ""]
    (out / "report.md").write_text("\n".join(lines))
    (out / "summary.json").write_text(json.dumps({"args": vars(a), "sim": sim, "real": real,
                                                  "win_rates": wr.to_dict(orient="index")}, indent=1))
    print("\n".join(lines[:12]), flush=True)
    print(f"wrote {out}/report.md ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
