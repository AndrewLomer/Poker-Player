"""Player styles from real data (tasks 6.3 / 10.2): presets of real players' stats, to make the model play a style.

The model plays whatever tendencies it is given (PlayerStats). A style preset is the pooled stats of one cluster of
real players (scripts/build_styles.py -> poker_player/styles.json; reports/styles/report.md): tight-aggressive,
tight-passive, loose-aggressive, loose-passive, maniac. Stats are per site x stakes where that folder had enough
players of the style, else pooled over all. Real styles are a continuum; a preset is a typical point, not a type.

    from poker_player.styles import style_stats, classify
    PlayerStats(**style_stats("loose-passive", "PS", "100NLH"))
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

PATH = Path(__file__).with_name("styles.json")
HANDS_SEEN = 1000.0          # history behind a preset: enough that the shrinkage toward the population is ~1%
STAT_KEYS = ["vpip", "pfr", "threebet", "limp", "fold_to_3bet", "cbet", "af", "open_mult", "open_min_rate",
             "reraise_mult", "bet_frac", "postflop_raise_mult", "allin_rate"]


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(PATH.read_text())


def names() -> list[str]:
    """Style names, loosest last."""
    return list(_data()["styles"])


def style_stats(name: str, site: str | None = None, stakes: str | None = None,
                hands_seen: float = HANDS_SEEN) -> dict:
    """PlayerStats fields for a style (site x stakes specific where available)."""
    styles = _data()["styles"]
    if name not in styles:
        raise ValueError(f"unknown style {name!r}; choose from {', '.join(styles)}")
    s = styles[name]
    t = s["by_site_stakes"].get(f"{site}|{stakes}", {}).get("stats") or s["stats"]
    out = {k: t[k] for k in STAT_KEYS if t.get(k) is not None}
    out.update(hands_seen=hands_seen, opens_seen=round(hands_seen * (t.get("opens_per_hand") or 0)),
               bets_seen=round(hands_seen * (t.get("bets_per_hand") or 0)))
    return out


def per_hand(name: str, site: str | None = None, stakes: str | None = None) -> dict:
    """The style's event counts per hand (features.EVENT_COLS + sizing.SIZE_EVENT_COLS), for simulator histories."""
    s = _data()["styles"][name]
    return s["by_site_stakes"].get(f"{site}|{stakes}", {}).get("per_hand") or s["per_hand"]


def classify(stats: dict) -> str:
    """Nearest style (cluster centre) for a player's VPIP, PFR, limp, 3-bet, AF."""
    d = _data()
    x = np.array([stats["vpip"], stats["pfr"], stats["limp"], stats["threebet"], np.log(max(stats["af"], 1e-3))])
    z = (x - np.array(d["scale"]["mean"])) / np.array(d["scale"]["sd"])
    return min(d["styles"], key=lambda n: float(np.sum((z - np.array(d["styles"][n]["centre"])) ** 2)))
