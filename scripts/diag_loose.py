"""Do the models under-predict loose players' preflop play on REAL test decisions? (loose-player gap in simulation)

    python scripts/diag_loose.py --n 400000

In simulation (reports/sim/summary.md) limps and min-opens are 5-17% too low on every site and the loosest profiles
play tighter than their real stats. This checks whether the models do the same on real test decisions, grouped by
the stats the model is given (hero_vpip, hero_limp: shrunk, earlier hands only):
  * unopened preflop spots (no raise yet, not the big blind): actual vs predicted limp (call) and raise rates;
  * facing exactly one raise preflop: actual vs predicted call (cold call) and raise rates.
Models: the LightGBM main model, and the card model (traj, as in the simulator) averaged over dealt hands (dealing
odds over the 169 classes; exact for a player's first preflop decision, which unopened spots are, and approximate
facing a raise because the dealt range then depends on earlier own actions, which are rare there).
Writes reports/eval/loose_players.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.cards import CLASS_PRIOR  # noqa: E402
from poker_player.models import MainModel, TrajModel  # noqa: E402

VPIP_BINS = [0, 0.15, 0.20, 0.25, 0.35, 0.50, 1.01]
LIMP_BINS = [0, 0.05, 0.10, 0.20, 0.35, 0.55, 1.01]


def table(df: pd.DataFrame, key: str, bins: list[float], cls: int, name: str) -> pd.DataFrame:
    g = pd.cut(df[key], bins, right=False, labels=[f"{lo:.0%}-{hi:.0%}" for lo, hi in zip(bins, bins[1:])])
    out = df.groupby(g, observed=True).agg(rows=("y", "size"), actual=("y", lambda s: float((s == cls).mean())),
                                           gbm=(f"gbm{cls}", "mean"), traj=(f"traj{cls}", "mean"))
    out["gbm/actual"] = out["gbm"] / out["actual"]
    out["traj/actual"] = out["traj"] / out["actual"]
    out.index.name = f"{name} by {key}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400_000, help="rows sampled per spot type")
    ap.add_argument("--min-hands", type=int, default=100, help="also report players with >= this many earlier hands")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = ROOT / "data/processed/features_v4"
    meta = json.loads((root / "meta.json").read_text())
    cols, n = meta["columns"], meta["rows"]["test"]
    X = np.memmap(root / "test.X.f32", dtype=np.float32, mode="r", shape=(n, len(cols)))
    y = np.memmap(root / "test.y.i8", dtype=np.int8, mode="r", shape=(n,))
    c = {k: cols.index(k) for k in ("street", "raises_this_street", "position", "hero_vpip", "hero_limp",
                                    "hero_hands_seen")}
    pos = meta["categories"]["position"]
    street = np.asarray(X[:, c["street"]])
    raises = np.asarray(X[:, c["raises_this_street"]])
    bb = np.asarray(X[:, c["position"]]) == pos.index("BB")
    rng = np.random.default_rng(a.seed)
    main_m, traj = MainModel(), TrajModel()
    lines = ["# Loose players on real test decisions: actual vs predicted preflop rates", "",
             "Built by scripts/diag_loose.py. Stats are the model's inputs (shrunk, earlier hands only). gbm = LightGBM "
             "main model; traj = the card model (simulator) averaged over dealt hands. ratio < 1 = model under-predicts.",
             ""]
    summary = {}
    for spot, mask, cls_list in (("unopened", (street == 0) & (raises == 0) & ~bb, [(1, "limp"), (2, "raise")]),
                                 ("facing one raise", (street == 0) & (raises == 1), [(1, "call"), (2, "3-bet")])):
        idx = np.flatnonzero(mask)
        idx = np.sort(rng.choice(idx, min(a.n, len(idx)), replace=False))
        Xs = np.asarray(X[idx])
        df = pd.DataFrame({"y": np.asarray(y[idx]), "hero_vpip": Xs[:, c["hero_vpip"]],
                           "hero_limp": Xs[:, c["hero_limp"]], "seen": Xs[:, c["hero_hands_seen"]]})
        pg = main_m.predict(Xs)
        pt = np.concatenate([np.einsum("k,nka->na", CLASS_PRIOR, traj.preflop(Xs[i:i + 20000]))
                             for i in range(0, len(Xs), 20000)])
        for k in range(3):
            df[f"gbm{k}"], df[f"traj{k}"] = pg[:, k], pt[:, k]
        for cls, name in cls_list:
            for sub, d in (("all players", df), (f"hands seen >= {a.min_hands}", df[df["seen"] >= a.min_hands])):
                for key, bins in (("hero_vpip", VPIP_BINS), ("hero_limp", LIMP_BINS)):
                    if name in ("raise", "3-bet", "call") and key == "hero_limp":
                        continue
                    t = table(d, key, bins, cls, f"{spot}: {name}, {sub},")
                    lines += [f"## {spot}: {name} rate, {sub}, by {key}", "", "```",
                              t.to_string(float_format=lambda v: f"{v:.4f}"), "```", ""]
                    summary[f"{spot} | {name} | {sub} | {key}"] = t.reset_index(drop=True).to_dict(orient="list")
        print(f"{spot}: {len(df):,} rows", flush=True)
    out = ROOT / "reports/eval/loose_players.md"
    out.write_text("\n".join(lines))
    (out.with_suffix(".json")).write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
