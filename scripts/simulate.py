"""Bot-vs-bot cash-game simulation (task 10.1): do model players, playing whole hands against each other, end up
with the same tendencies as the real players they imitate?

    python scripts/simulate.py --site PS --stakes 100NLH --players 6 --hands 100000 --out reports/sim/ps_100nl
    python scripts/simulate.py --hands 5000 --out reports/sim/quick           # a few minutes
    python scripts/simulate.py --profiles none --out reports/sim/ps_100nl     # every seat the same blank model player

How it plays: poker_player/sim.py (real cards, the API with hero cards on every decision, stats fed back after each
hand). Stacks (--stacks): 'real' (default with profiles) gives each profile, every hand, a stack drawn from that
player's own real starting stacks; 'fixed' gives everyone --stack-bb every hand.

Players (--profiles, task 10.2): by default every seat is taken by a real player's profile from
data/processed/profiles_v1/<site>_<stakes>_<players>max (scripts/build_profiles.py): their real stats as the start of
their history, a real session length, then the next profile sits down. The report then also checks, by the profiles'
real VPIP, whether each kind of player plays to its stats. --profiles none: blank players (no history) for the whole
run; the first --burn-in hands of each table are left out of the metrics.

Real reference: hands from data/processed/decisions_v2 for the same site x stakes with the same number of players dealt
(--real-files files sampled; for PS/FTP also the same table size).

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

from poker_player.features import EVENT_COLS, hand_events  # noqa: E402
from poker_player.sim import (  # noqa: E402
    SEAT_COUNT_SITES,
    STAT_ROW_COLS,
    Profiles,
    phh,
    simulate,
    table_stats,
    win_rates,
)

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


VPIP_BINS = [0, 0.15, 0.20, 0.25, 0.35, 0.50, 1.01]
CHECK = {"VPIP": ("vpip", "hands"), "PFR": ("pfr", "hands"), "limp": ("limp", "limp_opp"), "3-bet": ("tb", "tb_opp"),
         "fold to 3-bet": ("f3b", "f3b_opp"), "c-bet": ("cb", "cb_opp"), "AF": ("agg", "calls")}


def profile_check(dec: pd.DataFrame, who: dict, prof: Profiles) -> pd.DataFrame:
    """Do model players play to their profile? Players grouped by their profile's real VPIP; per group, each stat
    pooled over the group's simulated hands vs the same profiles' real rates (weighted by their simulated hands)."""
    d = dec[STAT_ROW_COLS].reset_index(drop=True).copy()
    d["hand_idx"] = pd.factorize(d["hand_id"])[0]
    sim = hand_events(d).groupby("player")[EVENT_COLS].sum()
    j = sim.index.map(who).to_numpy()
    real = pd.DataFrame(prof.ev[j], index=sim.index, columns=EVENT_COLS)
    vp = real["vpip"] / real["hands"]
    grp = pd.cut(vp, VPIP_BINS, right=False, labels=[f"{lo:.0%}-{hi:.0%}" for lo, hi in zip(VPIP_BINS, VPIP_BINS[1:])])
    w = sim["hands"]
    rows = {}
    for g in grp.cat.categories:
        m = grp == g
        if not m.any():
            continue
        r = {"seated player-hands": int(w[m].sum()), "players": int(m.sum())}
        for name, (a, o) in CHECK.items():
            r[f"{name} sim"] = sim.loc[m, a].sum() / max(sim.loc[m, o].sum(), 1)
            rate = real.loc[m, a] / real.loc[m, o].replace(0, np.nan)
            r[f"{name} real"] = float((rate * w[m]).sum() / w[m][rate.notna()].sum())
        rows[g] = r
    return pd.DataFrame(rows).T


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
    ap.add_argument("--stacks", choices=["real", "fixed"], default=None,
                    help="real: each profile's own real stacks (default with profiles); fixed: --stack-bb")
    ap.add_argument("--stack-bb", type=float, default=100)
    ap.add_argument("--profiles", default="auto",
                    help="profiles_v1 folder, 'auto' (the one for --site/--stakes/--players) or 'none'")
    ap.add_argument("--burn-in", type=int, default=None,
                    help="first hands per table left out of the metrics (default 0 with profiles, 100 without)")
    ap.add_argument("--min-hands", type=int, default=200, help="players in the per-player spread need this many")
    ap.add_argument("--real-files", type=int, default=600,
                    help="decisions_v2 files sampled for the real reference (60 gave gaps of up to 9%% from sampling alone)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from poker_player.predict import Predictor

    if a.profiles == "auto":
        a.profiles = f"data/processed/profiles_v1/{a.site}_{a.stakes}_{a.players}max"
        if not (ROOT / a.profiles).exists():
            raise SystemExit(f"no {a.profiles}: run scripts/build_profiles.py or pass --profiles none")
    prof = None if a.profiles == "none" else Profiles(ROOT / a.profiles)
    if a.stacks is None:
        a.stacks = "real" if prof is not None and prof.stacks else "fixed"
    if a.burn_in is None:
        a.burn_in = 100 if prof is None else 0
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P = Predictor()
    hands, rows = [], []
    last = [t0]

    def progress(_):
        if time.time() - last[0] > 60:
            last[0] = time.time()
            print(f"{len(hands):,}/{a.hands:,} hands | {len(rows):,} decisions | {time.time() - t0:.0f}s", flush=True)

    with open(out / "hands.phhs", "w") as f:
        for h, r in simulate(P, a.site, a.stakes, a.players, a.hands, a.tables, a.stack_bb, a.seed,
                                profiles=prof, real_stacks=a.stacks == "real", on_step=progress):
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
    if prof is not None:
        who = {p: j for h in hands for p, j in zip(h["players"], h["profiles"])}
        pc = profile_check(used, who, prof)
        seats = len(who)
    spread = pd.DataFrame({f"{who} {m}": v for who, s in (("sim", sim), ("real", real))
                           for m, v in s["player spread"].items()}).T

    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    players_txt = (f"Players: {seats:,} real-player profiles from {a.profiles} (real stats as their starting history, "
                   f"real session lengths)." if prof is not None else "Players: blank model players (no history at "
                   "the start), the same ones for the whole run.")
    if a.stacks == "real":
        sim_st = np.concatenate([np.array(h["stacks"]) / h["bb"] for h in used_hands])
        real_st = pd.read_parquet(ROOT / a.profiles / "stacks.parquet")["stack_bb"].to_numpy()
        q = (5, 25, 50, 75, 95)
        stack_txt = (f"Stacks: each profile's own real starting stacks, drawn every hand. Stack bb p5/p25/p50/p75/p95: "
                     f"sim {'/'.join(f'{np.percentile(sim_st, k):.0f}' for k in q)}, real "
                     f"{'/'.join(f'{np.percentile(real_st, k):.0f}' for k in q)}.")
    else:
        stack_txt = f"Stacks: {a.stack_bb:g} bb for everyone every hand (real stacks vary)."
    lines = [f"# Simulation: {a.site} {a.stakes}, {a.players} model players per table", "", players_txt, "",
             stack_txt, "",
             f"{len(hands):,} hands on {a.tables} tables ({len(rows):,} decisions, {sim_min:.0f} min), seed "
             f"{a.seed}. Metrics on {sim['hands']:,} hands (first {a.burn_in} "
             f"per table left out). Real: {real['hands']:,} hands with {a.players} players dealt from "
             f"{a.real_files} sampled decisions_v2 files. Raises the table could not play (made calls): "
             f"{mism}. Built by scripts/simulate.py.", "",
             "Stats are pooled over player-hands (made / opportunities), as the population values in training.", "",
             "## Largest relative gaps", "", "```", big.to_string(float_format=fmt), "```", "",
             "## All metrics", "", "```", comp.to_string(float_format=fmt), "```", "",
             f"## Per-player spread (players with >= {a.min_hands} hands)", "",
             "Real players differ from each other; the model players are one model whose only individual input is "
             "their own history.", "", "```", spread.to_string(float_format=fmt), "```", "",
             *(["## Do players play to their profile?", "",
                "Seated profiles grouped by their real VPIP (all their hands in the data). Per group: each stat "
                "pooled over the group's simulated hands (sim) vs the same profiles' real rates, weighted by their "
                "simulated hands (real). Profiles with few real hands have noisy real rates (and the model sees them "
                "shrunk to the population).", "", "```", pc.to_string(float_format=fmt), "```", ""]
               if prof is not None else []),
             "## Win rate by position (simulation; zero-sum, no rake)", "", "```", wr.to_string(float_format=fmt),
             "```", ""]
    (out / "report.md").write_text("\n".join(lines))
    (out / "summary.json").write_text(json.dumps({"args": vars(a), "sim": sim, "real": real,
                                                  "win_rates": wr.to_dict(orient="index"),
                                                  **({"profile_check": pc.to_dict(orient="index")} if prof is not None
                                                     else {})}, indent=1))
    print("\n".join(lines[:12]), flush=True)
    print(f"wrote {out}/report.md ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
