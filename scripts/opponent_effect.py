"""Do real players adjust to their opponents' tendencies, and does the model?

    python scripts/opponent_effect.py --out reports/eval/opponents

On the test split (features_v4 test rows, non-IPN), in fixed spots, compares the real action rate with the main
model's predicted rate (LightGBM probabilities cached in test.mainlp.f16, the base the neural model builds on)
across the villain's stats (the last bettor / raiser, else the only opponent; stats from earlier hands):
  * quintiles of the villain stat (villain >= 200 earlier hands);
  * extreme villains only (>= 500 hands), e.g. openers with PFR < 8% vs > 35%;
  * residual (real - model) by decile over all heads-up postflop spots facing a bet: a trend would mean the model
    under-uses the stat.
For scale, the same spot by the acting player's own stat. Also reports how many earlier hands back the stats.
Writes report.md and summary.json (aggregates only).
"""

from __future__ import annotations

import argparse
import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NEED = ["position", "street", "site", "num_active", "raises_this_street", "limpers", "callers_since_raise",
        "last_aggressor_pos", "facing_bet", "is_preflop_aggressor", "villain_aggr_prev_street",
        "hero_vpip", "hero_hands_seen", "opp_hands_seen",
        "vil_vpip", "vil_pfr", "vil_cbet", "vil_af", "vil_hands_seen"]
LAB = {0: "fold", 2: "bet/raise"}


def load(root: Path) -> pd.DataFrame:
    m = json.loads((root / "meta.json").read_text())
    cols, n, cats = m["columns"], m["rows"]["test"], m["categories"]
    X = np.memmap(root / "test.X.f32", np.float32, "r", shape=(n, len(cols)))
    D = pd.DataFrame({c: np.asarray(X[:, cols.index(c)]) for c in NEED})
    for c in ("position", "street", "site", "last_aggressor_pos"):
        D[c] = pd.Categorical.from_codes(D[c].fillna(-1).astype(int), cats[c])
    D["y"] = np.fromfile(root / "test.y.i8", np.int8)
    p = np.exp(np.memmap(root / "test.mainlp.f16", np.float16, "r", shape=(n, 3)).astype(np.float32))
    p /= p.sum(1, keepdims=True)
    D["p0"], D["p2"] = p[:, 0], p[:, 2]
    return D[D.site != "IPN"]


def spots(D: pd.DataFrame) -> dict:
    hu = D.num_active == 2
    return {
        "BB facing a steal (CO/BTN/SB single open)": (
            D[(D.street == "preflop") & (D.position == "BB") & (D.raises_this_street == 1) & (D.limpers == 0)
              & (D.callers_since_raise == 0) & D.last_aggressor_pos.isin(["CO", "BTN", "SB"])],
            "vil_pfr", 0, (0.08, 0.35)),
        "Heads-up flop facing a c-bet": (
            D[(D.street == "flop") & hu & (D.facing_bet == 1) & (D.is_preflop_aggressor == 0)
              & (D.raises_this_street == 1) & (D.villain_aggr_prev_street == 1)],
            "vil_cbet", 0, (0.45, 0.9)),
        "Heads-up flop c-bet chance (checked to the preflop raiser)": (
            D[(D.street == "flop") & hu & (D.facing_bet == 0) & (D.is_preflop_aggressor == 1)],
            "vil_vpip", 2, (0.15, 0.55)),
        "Heads-up river facing a bet": (
            D[(D.street == "river") & hu & (D.facing_bet == 1)], "vil_af", 0, (1.2, 5.0)),
    }


def rate(x: pd.DataFrame, cls: int) -> tuple[float, float, float]:
    r = float((x.y == cls).mean())
    return 100 * r, 196 * sqrt(r * (1 - r) / max(len(x), 1)), 100 * float(x[f"p{cls}"].mean())


def quintiles(s: pd.DataFrame, stat: str, cls: int) -> list[dict]:
    q = pd.qcut(s[stat], 5, duplicates="drop")
    out = []
    for iv, x in s.groupby(q, observed=True):
        r, ci, m = rate(x, cls)
        out.append({"bin": f"{iv.left:.2f}-{iv.right:.2f}", "n": len(x), "real": round(r, 1), "model": round(m, 1)})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/processed/features_v4")
    ap.add_argument("--out", default="reports/eval/opponents")
    a = ap.parse_args(argv)
    D = load(ROOT / a.features)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    S: dict = {"rows": len(D), "coverage": {}, "spots": {}}
    L = ["# Do players adjust to their opponents? (test split, non-IPN)", "",
         "Real action rate vs the main model's predicted rate on the same test rows, by the villain's stats (last "
         "bettor / raiser, else the only opponent; from earlier hands). Model = LightGBM main probabilities, the base "
         "the neural model builds on. Built by scripts/opponent_effect.py.", "", "## How much history backs the stats", "",
         "| street | villain known | villain earlier hands (25% / median / 75%) | acting player median |", "|---|---|---|---|"]
    for st in ("preflop", "flop", "turn", "river"):
        s = D[D.street == st]
        v = s.vil_hands_seen
        q = np.nanpercentile(v, [25, 50, 75])
        S["coverage"][st] = {"villain_known": round(float(v.notna().mean()), 3), "villain_hands_q": q.round(0).tolist(),
                             "hero_hands_median": float(np.nanmedian(s.hero_hands_seen))}
        L.append(f"| {st} | {100 * v.notna().mean():.0f}% | {q[0]:,.0f} / {q[1]:,.0f} / {q[2]:,.0f} | "
                 f"{np.nanmedian(s.hero_hands_seen):,.0f} |")
    for name, (s, stat, cls, (lo, hi)) in spots(D).items():
        lab = LAB[cls]
        s2 = s[s.vil_hands_seen >= 200]
        qv = quintiles(s2, stat, cls)
        own = quintiles(s[s.hero_hands_seen >= 200], "hero_vpip", cls)
        s5 = s[s.vil_hands_seen >= 500]
        ext = {}
        for tag, mk in (("low", s5[stat] < lo), ("high", s5[stat] > hi)):
            r, ci, m = rate(s5[mk], cls)
            ext[tag] = {"n": int(mk.sum()), "real": round(r, 1), "ci": round(ci, 1), "model": round(m, 1)}
        S["spots"][name] = {"stat": stat, "action": lab, "villain_quintiles": qv, "own_vpip_quintiles": own,
                            "extremes": ext, "extreme_cut": [lo, hi]}
        L += ["", f"## {name}: {lab} %", "",
              f"By villain `{stat}` quintile (villain >= 200 hands, n = {len(s2):,}), and for scale by the acting "
              f"player's own VPIP:", "", "| villain bin | n | real | model | | own VPIP bin | real | model |",
              "|---|---|---|---|---|---|---|---|"]
        for v, o in zip(qv, own):
            L.append(f"| {v['bin']} | {v['n']:,} | {v['real']} | {v['model']} | | {o['bin']} | {o['real']} | "
                     f"{o['model']} |")
        L += ["", f"Extreme villains (>= 500 hands): `{stat}` < {lo}: real {ext['low']['real']} ± {ext['low']['ci']} "
              f"(n {ext['low']['n']:,}), model {ext['low']['model']}; > {hi}: real {ext['high']['real']} ± "
              f"{ext['high']['ci']} (n {ext['high']['n']:,}), model {ext['high']['model']}."]
    P = D[(D.street != "preflop") & (D.num_active == 2) & (D.facing_bet == 1) & (D.vil_hands_seen >= 200)]
    L += ["", "## Residual: does the model under-use the villain's stats?", "",
          f"All heads-up postflop spots facing a bet (villain >= 200 hands, n = {len(P):,}): real minus model fold %, "
          "by villain-stat decile. A trend would mean real players react more than the model.", ""]
    S["residual"] = {}
    for stat in ("vil_af", "vil_vpip", "vil_cbet"):
        g = P.groupby(pd.qcut(P[stat], 10, duplicates="drop"), observed=True)
        res = ((g.apply(lambda x: (x.y == 0).mean()) - g.p0.mean()) * 100).round(1).tolist()
        S["residual"][stat] = res
        L.append(f"- `{stat}`: {', '.join(f'{r:+.1f}' for r in res)}")
    (out / "report.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
