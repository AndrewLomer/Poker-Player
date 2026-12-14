"""Player styles from real data (tasks 6.3 / 10.2): cluster real players by their stats, write presets.

    python scripts/build_styles.py

Players: every profile in data/processed/profiles_v1 (scripts/build_profiles.py; one folder per site x stakes x table
size, 6-max folders only) with at least --min-hands hands. Each player = their month's rates from summed counts:
VPIP, PFR, limp, 3-bet and log AF (postflop (bets + raises) / calls), standardised over all players. k-means (--k,
each folder weighted equally so PS 25NL's many players do not set the clusters) groups them; each cluster is named by
matching its centre (VPIP, PFR) to the nearest of NAMES' archetypes (one name per cluster).

A style's preset = its members' POOLED rates (summed made / opportunities, so long-history players weigh more) for
all stats the API takes, sizing stats included, overall and per site x stakes where the folder has >= --min-players
members. Stats count hands at every table size, as the model's stat inputs do in training (a player's stats are
over all their earlier hands), so presets are in the form the model expects. Shares = share of the hands dealt at
full 6-handed tables (profiles' weight), i.e. who you meet at a 6-max table; 'full_table_share' = the share of a
style's hands that were at such tables (maniacs: mostly heads-up / short-handed play).

Writes poker_player/styles.json (shipped with the code; poker_player/styles.py reads it) and reports/styles/report.md.
Real styles form a continuum, not separate groups (silhouette ~0.2-0.3 for any k), so a style is a typical point of a
region, not a type players belong to.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# archetype centres in (VPIP, PFR) used only to name clusters
NAMES = {"tight-aggressive": (0.16, 0.12), "tight-passive": (0.20, 0.07), "loose-aggressive": (0.28, 0.20),
         "loose-passive": (0.45, 0.10), "maniac": (0.55, 0.40)}
DESCRIBE = {"tight-aggressive": "few hands, raises them: the typical regular",
            "tight-passive": "few hands, limps and calls more than raises",
            "loose-aggressive": "more hands, raises a lot, 3-bets often",
            "loose-passive": "many hands, limps and calls a lot (the classic fish)",
            "maniac": "very many hands, raises most of them (mostly heads-up / short-handed specialists)"}
FEATS = ["vpip", "pfr", "limp", "threebet", "log_af"]


def rates(c: pd.DataFrame | pd.Series) -> dict:
    """Pooled stats from summed counts (made / opportunities; size means = sum / count)."""
    s = c.sum() if isinstance(c, pd.DataFrame) else c
    div = lambda a, b: float(s[a] / s[b]) if s[b] > 0 else None  # noqa: E731
    out = {"vpip": div("vpip", "hands"), "pfr": div("pfr", "hands"), "threebet": div("tb", "tb_opp"),
           "limp": div("limp", "limp_opp"), "fold_to_3bet": div("f3b", "f3b_opp"), "cbet": div("cb", "cb_opp"),
           "af": div("agg", "calls"), "open_mult": div("s_open", "n_open"), "open_min_rate": div("n_open_min", "n_open"),
           "reraise_mult": div("s_rr", "n_rr"), "bet_frac": div("s_bet", "n_bet"),
           "postflop_raise_mult": div("s_praise", "n_praise"), "allin_rate": div("n_allin", "n_aggr"),
           "opens_per_hand": div("n_open", "hands"), "bets_per_hand": div("n_bet", "hands")}
    return {k: (round(v, 4) if v is not None else None) for k, v in out.items()}


def per_hand(c: pd.DataFrame) -> dict:
    """Summed event counts per hand (EVENT_COLS + SIZE_EVENT_COLS): a simulator seat's history = these x its hands."""
    from poker_player.features import EVENT_COLS
    from poker_player.sizing import SIZE_EVENT_COLS

    s = c[EVENT_COLS + SIZE_EVENT_COLS].sum()
    return {k: round(float(s[k] / s["hands"]), 5) for k in EVENT_COLS + SIZE_EVENT_COLS}


def player_rates(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"vpip": d.vpip / d.hands, "pfr": d.pfr / d.hands,
                         "limp": d.limp / d["limp_opp"].clip(lower=1), "threebet": d.tb / d["tb_opp"].clip(lower=1),
                         "log_af": np.log(d["agg"].clip(lower=1) / d["calls"].clip(lower=1))})


def main(argv=None) -> None:
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default="data/processed/profiles_v1")
    ap.add_argument("--min-hands", type=int, default=300)
    ap.add_argument("--min-players", type=int, default=30)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="poker_player/styles.json")
    ap.add_argument("--report", default="reports/styles/report.md")
    a = ap.parse_args(argv)
    assert a.k == len(NAMES), "one name per cluster: change NAMES with --k"

    parts, small = [], {}
    for p in sorted(glob.glob(str(ROOT / a.profiles / "*_6max" / "profiles.parquet"))):
        folder = Path(p).parent.name
        site, stakes, _ = folder.split("_")
        d = pd.read_parquet(p)
        small[f"{site}|{stakes}"] = float(d.loc[d.hands < a.min_hands, "weight"].sum() / d.weight.sum())
        d = d[d.hands >= a.min_hands].copy()
        d["key"] = f"{site}|{stakes}"
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    R = player_rates(D)
    mean, sd = R.mean().to_numpy(), R.std().to_numpy()
    Z = (R.to_numpy() - mean) / sd
    w = 1.0 / D.groupby("key")["key"].transform("size").to_numpy()
    km = KMeans(a.k, n_init=20, random_state=a.seed).fit(Z, sample_weight=w)
    lab = km.labels_
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(Z), min(20000, len(Z)), replace=False)
    sil = {k: round(float(silhouette_score(Z[idx], KMeans(k, n_init=5, random_state=a.seed)
                                           .fit(Z, sample_weight=w).labels_[idx])), 3) for k in range(2, 8)}

    centres = km.cluster_centers_ * sd + mean               # in rate units (log_af in log)
    names = list(NAMES)
    cost = np.array([[np.hypot(c[0] - NAMES[n][0], c[1] - NAMES[n][1]) for n in names] for c in centres])
    rows, cols = linear_sum_assignment(cost)
    name_of = {int(r): names[c] for r, c in zip(rows, cols)}
    D["style"] = [name_of[int(c)] for c in lab]

    S = {"version": 1, "min_hands": a.min_hands, "features": FEATS, "scale": {"mean": mean.tolist(), "sd": sd.tolist()},
         "silhouette": sil, "not_classified_share": small, "styles": {}}
    for k in sorted(name_of, key=lambda k: centres[k][0]):
        n = name_of[k]
        m = D[D["style"] == n]
        by = {}
        for key, g in m.groupby("key"):
            tot = D.loc[D["key"] == key, "weight"].sum()
            entry = {"players": int(len(g)), "hand_share": round(float(g.weight.sum() / tot), 4) if tot else None,
                     "full_table_share": round(float(g.weight.sum() / g.hands.sum()), 3)}
            if len(g) >= a.min_players:
                entry["stats"] = rates(g)
                entry["per_hand"] = per_hand(g)
            by[key] = entry
        S["styles"][n] = {"description": DESCRIBE[n], "centre": [round(float(x), 4) for x in km.cluster_centers_[k]],
                          "players": int(len(m)), "hand_share": round(float(m.weight.sum() / D.weight.sum()), 4),
                          "full_table_share": round(float(m.weight.sum() / m.hands.sum()), 3),
                          "stats": rates(m), "per_hand": per_hand(m), "by_site_stakes": by}
    out = ROOT / a.out
    out.write_text(json.dumps(S, indent=1))

    L = ["# Player styles from real data", "",
         f"Built by scripts/build_styles.py from {a.profiles} (6-max folders), players with >= {a.min_hands} hands "
         f"({len(D):,} players). k-means with k = {a.k} on VPIP, PFR, limp, 3-bet, log AF (standardised; folders "
         "weighted equally). Stats below are pooled over each style's members (whole month).", "",
         "Real styles are a continuum: silhouette by k " + ", ".join(f"{k}: {v}" for k, v in sil.items())
         + " (0.25 = weak structure). A style is a typical point of a region of that continuum.", "",
         "| style | players | share of 6-max hands | their hands at 6-max | VPIP | PFR | limp | 3-bet | fold to 3-bet | c-bet | AF | open x | min-open |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}"  # noqa: E731
    for n, s in S["styles"].items():
        t = s["stats"]
        L.append(f"| {n} | {s['players']:,} | {100 * s['hand_share']:.1f}% | {100 * s['full_table_share']:.0f}% | {pct(t['vpip'])} | {pct(t['pfr'])} | "
                 f"{pct(t['limp'])} | {pct(t['threebet'])} | {pct(t['fold_to_3bet'])} | {pct(t['cbet'])} | "
                 f"{t['af']:.2f} | {t['open_mult']:.2f} | {pct(t['open_min_rate'])} |")
    L += ["", "Share of hands at full 6-handed tables by site x stakes (players below the hand minimum are not classified; "
          "their share in the last column; Ongame has few 6-handed hands):", "",
          "| site x stakes | " + " | ".join(S["styles"]) + " | not classified |",
          "|---|" + "---|" * (len(S["styles"]) + 1)]
    for key in sorted(small):
        L.append(f"| {key} | " + " | ".join(f"{100 * (s['by_site_stakes'].get(key, {}).get('hand_share') or 0):.1f}%"
                                             for s in S["styles"].values()) + f" | {100 * small[key]:.1f}% |" if small[key] == small[key] else " | - |")
    L += ["", "VPIP / PFR by site x stakes (presets use these where a style has >= "
          f"{a.min_players} players there, else the pooled row above):", "",
          "| site x stakes | " + " | ".join(S["styles"]) + " |", "|---|" + "---|" * len(S["styles"])]
    for key in sorted(small):
        cells = []
        for s in S["styles"].values():
            t = s["by_site_stakes"].get(key, {}).get("stats")
            cells.append("-" if t is None else f"{pct(t['vpip'])} / {pct(t['pfr'])}")
        L.append(f"| {key} | " + " | ".join(cells) + " |")
    rep = ROOT / a.report
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
