"""Seat real-data styles at a simulated table and check each plays to its preset (tasks 6.3 / 10.2).

    python scripts/style_table.py --site PS --stakes 100NLH --hands 20000 \\
        --styles tight-aggressive,tight-passive,loose-aggressive,loose-passive,maniac,tight-aggressive

Every seat keeps its style for the whole run: its history starts as the style's real per-hand counts x --history
hands (poker_player.styles; scripts/build_styles.py), and like any simulated player its stats then update with what
it plays. Stacks are --stack-bb for everyone, every hand. Per style: simulated VPIP, PFR, limp, 3-bet, fold to 3-bet,
c-bet, AF and win rate vs two real references:
  * at full tables: how the real players of that style (profiles_v1 of the site x stakes, classified with
    poker_player.styles.classify on their month's stats) played in hands with the same number of players dealt
    (decisions_v2, --real-files sampled files; needs the data, --real-files 0 skips it). This is the fair target.
  * preset: the style's stats over hands at ALL table sizes, which is what the model is given (as in training).
    The two differ most for the maniac style, whose players mostly play heads-up.
Writes report.md and summary.json (and the simulated decisions.parquet / hands.parquet, gitignored) to --out;
--reuse re-scores a finished run.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.features import EVENT_COLS, hand_events  # noqa: E402
from poker_player.sim import SEAT_COUNT_SITES, STAT_ROW_COLS, Profiles, simulate  # noqa: E402
from poker_player.styles import classify, style_stats  # noqa: E402
from poker_player.styles import names as style_names

CHECK = {"VPIP": ("vpip", "hands", "vpip"), "PFR": ("pfr", "hands", "pfr"), "limp": ("limp", "limp_opp", "limp"),
         "3-bet": ("tb", "tb_opp", "threebet"), "fold to 3-bet": ("f3b", "f3b_opp", "fold_to_3bet"),
         "c-bet": ("cb", "cb_opp", "cbet"), "AF": ("agg", "calls", "af")}


def events(dec: pd.DataFrame) -> pd.DataFrame:
    d = dec[STAT_ROW_COLS].reset_index(drop=True).copy()
    d["hand_idx"] = pd.factorize(d["hand_id"])[0]
    return hand_events(d)


def real_by_style(site: str, stakes: str, n: int, files: int, seed: int) -> pd.DataFrame | None:
    """Summed EVENT_COLS per style for real players of the site x stakes in hands with n players dealt (and n seats
    where known), players classified by their whole-month profile."""
    import glob

    folder = ROOT / f"data/processed/profiles_v1/{site}_{stakes}_{n}max"
    paths = sorted(p for f in glob.glob(str(ROOT / "data/processed/decisions_v2/*"))
                   if Path(f).name.startswith(f"{site}-") and f"_{stakes}_" in Path(f).name
                   for p in glob.glob(f"{f}/*.parquet"))
    if not files or not paths or not (folder / "profiles.parquet").exists():
        return None
    prof = pd.read_parquet(folder / "profiles.parquet")
    prof = prof[prof["hands"] >= 300]
    rates = pd.DataFrame({"vpip": prof["vpip"] / prof["hands"], "pfr": prof["pfr"] / prof["hands"],
                          "limp": prof["limp"] / prof["limp_opp"].clip(lower=1),
                          "threebet": prof["tb"] / prof["tb_opp"].clip(lower=1),
                          "af": prof["agg"].clip(lower=1) / prof["calls"].clip(lower=1)})
    style = {p: classify(r) for p, r in zip(prof["player"], rates.to_dict("records"))}
    rng = np.random.default_rng(seed)
    acc = []
    for i in sorted(rng.choice(len(paths), min(files, len(paths)), replace=False)):
        d = pd.read_parquet(paths[i], columns=list(dict.fromkeys(STAT_ROW_COLS + ["num_players", "seat_count"])))
        keep = d["num_players"] == n
        if site in SEAT_COUNT_SITES:
            keep &= d["seat_count"] == n
        d = d[keep]
        if len(d):
            ev = events(d)
            ev["style"] = ev["player"].astype(str).map(style)
            acc.append(ev.dropna(subset=["style"]))
    return pd.concat(acc).groupby("style")[EVENT_COLS].sum() if acc else None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="PS")
    ap.add_argument("--stakes", default="100NLH")
    ap.add_argument("--styles", default="tight-aggressive,tight-passive,loose-aggressive,loose-passive,maniac,"
                    "tight-aggressive", help="one style per seat, comma separated")
    ap.add_argument("--hands", type=int, default=20000)
    ap.add_argument("--tables", type=int, default=128)
    ap.add_argument("--history", type=int, default=1000, help="hands of real-style history each seat starts with")
    ap.add_argument("--stack-bb", type=float, default=100)
    ap.add_argument("--real-files", type=int, default=400, help="decisions_v2 files for the real reference (0 = skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/styles/sim_ps_100nl")
    ap.add_argument("--reuse", action="store_true", help="re-score the run saved in --out")
    a = ap.parse_args(argv)
    from poker_player.predict import Predictor

    seats = [x.strip() for x in a.styles.split(",")]
    for x in seats:
        if x not in style_names():
            raise SystemExit(f"unknown style {x!r}; choose from {', '.join(style_names())}")
    prof = Profiles.from_styles(seats, a.site, a.stakes, a.history)
    index = {n: k for k, n in enumerate(prof.player)}
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.reuse:
        dec = pd.read_parquet(out / "decisions.parquet")
        hands = pd.read_parquet(out / "hands.parquet").to_dict("records")
        minutes = json.loads((out / "run.json").read_text())["minutes"]
    else:
        P = Predictor()
        hands, rows = [], []
        for h, r in simulate(P, a.site, a.stakes, len(seats), a.hands, a.tables, a.stack_bb, a.seed, profiles=prof,
                             seat_profiles=[index[x] for x in seats]):
            hands.append(h)
            rows += r
        minutes = (time.time() - t0) / 60
        dec = pd.DataFrame(rows)
        dec.drop(columns=["hole_cards"], errors="ignore").to_parquet(out / "decisions.parquet")
        pd.DataFrame(hands).to_parquet(out / "hands.parquet")
        (out / "run.json").write_text(json.dumps({"minutes": round(minutes, 1)}))
    ev = events(dec).groupby("player")[EVENT_COLS].sum()
    style_of = {p: str(prof.player[j]) for h in hands for p, j in zip(h["players"], h["profiles"])}
    ev["style"] = ev.index.map(style_of)
    net = {}
    for h in hands:
        for p, j, v in zip(h["players"], h["profiles"], h["net"]):
            net.setdefault(str(prof.player[j]), []).append(v / h["bb"])
    real = real_by_style(a.site, a.stakes, len(seats), a.real_files, a.seed)
    S = {"site": a.site, "stakes": a.stakes, "seats": seats, "hands": len(hands), "minutes": round(minutes, 1),
         "real_files": a.real_files if real is not None else 0, "styles": {}}
    L = [f"# Real-data styles at a simulated table: {a.site} {a.stakes}", "",
         f"Seats: {', '.join(seats)}. {len(hands):,} hands on {a.tables} tables ({len(dec):,} decisions, "
         f"{minutes:.0f} min), {a.stack_bb:g} bb stacks, seed {a.seed}. Each seat starts with {a.history} hands of its "
         "style's real history and keeps updating it. Built by scripts/style_table.py.", "",
         "Each cell: simulated / real players of the style at full tables with the same number of players dealt "
         f"({a.real_files} sampled decisions_v2 files; the fair target) / preset = the style's stats over all table "
         "sizes, which the model is given. bb/100 is the simulated win rate at this table.", "",
         "| style | player-hands | " + " | ".join(CHECK) + " | bb/100 |", "|---|---|" + "---|" * (len(CHECK) + 1)]
    for n in dict.fromkeys(seats):
        g = ev[ev["style"] == n][EVENT_COLS].sum()
        target = style_stats(n, a.site, a.stakes)
        row = {"player_hands": int(g["hands"])}
        cells = []
        rg = real.loc[n] if real is not None and n in real.index else None
        if rg is not None:
            row["real_player_hands"] = int(rg["hands"])
        for name, (m, o, key) in CHECK.items():
            sim = float(g[m] / g[o]) if g[o] else float("nan")
            rv = float(rg[m] / rg[o]) if rg is not None and rg[o] else float("nan")
            row[name] = {"sim": round(sim, 4), "real_full_tables": round(rv, 4), "preset": target.get(key)}
            f = (lambda v: f"{v:.2f}") if name == "AF" else (lambda v: f"{100 * v:.1f}")
            cells.append(f"{f(sim)} / {f(rv)} / {f(target[key])}")
        wr = 100 * float(np.mean(net[n]))
        se = 100 * float(np.std(net[n]) / np.sqrt(len(net[n])))
        row["bb_per_100"], row["bb_per_100_se"] = round(wr, 1), round(se, 1)
        S["styles"][n] = row
        L.append(f"| {n} | {row['player_hands']:,} | " + " | ".join(cells) + f" | {wr:+.1f} ± {1.96 * se:.1f} |")
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
