"""Side-by-side summary of several simulator runs (scripts/simulate.py outputs): sim vs real per site x stakes.

    python scripts/compare_sims.py reports/sim/ps_100nl_within reports/sim/ps_25nl ... --out reports/sim/summary.md

For each run: the key metrics as sim / real, and the run's largest relative gap (|sim / real - 1|, metrics with
real >= 0.01, all-in share left out where the real data has no stacks).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = [("stats", "vpip", "VPIP"), ("stats", "pfr", "PFR"), ("stats", "threebet", "3-bet"), ("stats", "limp", "limp"),
       ("stats", "fold_to_3bet", "fold to 3-bet"), ("stats", "cbet", "c-bet"), ("stats", "af", "AF"),
       ("sizing", "open_mult", "open size (x)"), ("sizing", "open_min_rate", "min-open"),
       ("sizing", "bet_frac", "bet (pot)"), ("sizing", "postflop_raise_mult", "postflop raise (x)"),
       ("flow", "all-in share of bets/raises", "all-in share"), ("flow", "hands reaching the flop", "flop"),
       ("flow", "hands reaching showdown", "showdown"), ("flow", "WTSD (showdown | saw flop)", "WTSD")]
PCT = {"VPIP", "PFR", "3-bet", "limp", "fold to 3-bet", "c-bet", "min-open", "all-in share", "flop", "showdown", "WTSD"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="reports/sim/summary.md")
    a = ap.parse_args()
    cells, ratios, info = {}, {}, []
    for r in a.runs:
        s = json.loads((ROOT / r / "summary.json").read_text())
        name = f"{s['args']['site']} {s['args']['stakes'].removesuffix('H')}"
        if s["args"]["players"] != 6:
            name += f" {s['args']['players']}p"
        col, rat = {}, {}
        for group, k, label in KEY:
            v, w = s["sim"][group].get(k), s["real"][group].get(k)
            if v is None or w is None:
                continue
            f = (lambda x: f"{100 * x:.1f}") if label in PCT else (lambda x: f"{x:.2f}")
            col[label] = f"{f(v)} / {f(w)}"
            if abs(w) >= 0.01 and not (label == "all-in share" and s["args"]["site"] == "IPN"):
                rat[label] = v / w - 1
        cells[name], ratios[name] = col, pd.Series(rat)
        worst = ratios[name].abs().sort_values(ascending=False).head(3)
        stacks = s["args"].get("stacks", "fixed")
        info.append(f"- {name}: {s['sim']['hands']:,} sim hands vs {s['real']['hands']:,} real, stacks {stacks}; "
                    f"largest gaps: " + ", ".join(f"{k} {100 * ratios[name][k]:+.0f}%" for k in worst.index) +
                    f" ({r})")
    t = pd.DataFrame(cells).reindex([k[2] for k in KEY])
    within = pd.DataFrame(ratios).abs()
    share = (within <= 0.10).sum() / within.notna().sum()
    lines = ["# Simulator vs real play by site x stakes", "",
             "Each cell: sim / real (percent for rates). 6 players dealt per table unless the name says otherwise "
             "(real: hands with the same number of players dealt; PS/FTP also the same table size); real-player "
             "profiles. iPoker: no real stacks (sim 100 bb), all-ins unmarked in the real data (all-in share not "
             "compared, real postflop raise size inflated), session lengths copied from PS 100NL. Built by "
             "scripts/compare_sims.py from each run's summary.json.", "", "```", t.to_string(), "```", "",
             "Share of these metrics within 10% of real: " +
             ", ".join(f"{k} {100 * v:.0f}%" for k, v in share.items()), "", *info, ""]
    (ROOT / a.out).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
