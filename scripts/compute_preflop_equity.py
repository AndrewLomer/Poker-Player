"""Equity of each of the 169 preflop hand classes against one random hand (Monte Carlo, seeded).

    python scripts/compute_preflop_equity.py --deals 6000

Writes poker_player/preflop_equity.json (class name -> equity, ties count half).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.cards import CLASS_NAMES  # noqa: E402

DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]


def combo(name: str) -> str:
    if len(name) == 2:
        return name[0] + "c" + name[1] + "d"
    return name[0] + "c" + name[1] + ("c" if name[2] == "s" else "d")


def equity(args) -> float:
    name, deals, seed = args
    from pokerkit import StandardHighHand

    rng = random.Random(seed)
    hero = combo(name)
    rest = [c for c in DECK if c not in (hero[:2], hero[2:])]
    score = 0.0
    for _ in range(deals):
        cards = rng.sample(rest, 7)
        vil, board = "".join(cards[:2]), "".join(cards[2:])
        h, v = StandardHighHand.from_game(hero, board), StandardHighHand.from_game(vil, board)
        score += 1.0 if h > v else 0.5 if h == v else 0.0
    return score / deals


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        eq = list(pool.map(equity, [(n, args.deals, i) for i, n in enumerate(CLASS_NAMES)]))
    out = ROOT / "poker_player" / "preflop_equity.json"
    out.write_text(json.dumps({n: round(e, 4) for n, e in zip(CLASS_NAMES, eq)}, indent=0))
    print({n: round(e, 3) for n, e in zip(CLASS_NAMES, eq) if n in ("AA", "KK", "AKs", "AKo", "72o", "22", "T9s")})


if __name__ == "__main__":
    main()
