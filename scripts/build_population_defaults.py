"""Population defaults per site x stakes for the inference API (poker_player.predict): the value each player
tendency feature takes for a player with no history.

    python scripts/build_population_defaults.py      # -> models/population_v1.json

Training shrinks every stat toward its folder's population rate, so a player with no earlier hands has exactly
that rate. It is read back as the most common value of each hero_* column among rows with no history
(hero_hands_seen = 0 for the player stats; hero_opens_seen = 0 and hero_bets_seen = 0 for the sizing stats).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PLAYER = ["vpip", "pfr", "threebet", "limp", "fold_to_3bet", "cbet", "af"]
SIZING = ["open_mult", "open_min_rate", "reraise_mult", "bet_frac", "postflop_raise_mult", "allin_rate"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/sizing_v2")
    ap.add_argument("--max-rows", type=int, default=15_000_000)
    ap.add_argument("--out", default="models/population_v1.json")
    args = ap.parse_args()
    root = Path(args.data)
    meta = json.loads((root / "meta.json").read_text())
    cols, cats = meta["columns"], meta["categories"]
    n = min(meta["rows"]["train"], args.max_rows)
    X = np.memmap(root / "train.X.f32", np.float32, "r", shape=(meta["rows"]["train"], len(cols)))
    need = ["site", "stakes", "hero_hands_seen", "hero_opens_seen", "hero_bets_seen"] + \
        [f"hero_{s}" for s in PLAYER + SIZING]
    parts = []
    for i in range(0, n, 2_000_000):
        x = np.asarray(X[i:min(i + 2_000_000, n)])
        parts.append(pd.DataFrame({c: x[:, cols.index(c)] for c in need}))
    D = pd.concat(parts, ignore_index=True)
    D["site"] = np.array(cats["site"])[D["site"].astype(int)]
    D["stakes"] = np.array(cats["stakes"])[D["stakes"].astype(int)]

    def mode(s: pd.Series) -> float:
        return float(s.round(6).mode().iloc[0]) if len(s) else float("nan")

    out = {}
    for (site, stakes), g in D.groupby(["site", "stakes"]):
        new_p = g[g["hero_hands_seen"] == 0]
        new_s = g[(g["hero_opens_seen"] == 0) & (g["hero_bets_seen"] == 0)]
        out[f"{site}|{stakes}"] = {
            "rows_no_history": int(len(new_p)),
            **{s: mode(new_p[f"hero_{s}"]) for s in PLAYER},
            **{s: mode(new_s[f"hero_{s}"]) for s in SIZING},
        }
    allp = {s: float(np.median([v[s] for v in out.values()])) for s in PLAYER + SIZING}
    Path(args.out).write_text(json.dumps({"by_site_stakes": out, "overall_median": allp,
                                          "note": __doc__.strip().splitlines()[0]}, indent=2))
    print(pd.DataFrame(out).T.round(3).to_string())


if __name__ == "__main__":
    main()
