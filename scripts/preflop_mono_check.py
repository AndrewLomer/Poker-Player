"""Preflop premium folds and fold-monotonicity violations of latent-card policies in common API spots.

    python scripts/preflop_mono_check.py --models models/traj_v3 models/traj_v5_mono --sites ABS PTY PS

For each spot x site: P(fold) of a few hands and the summed violations max(0, log P(fold|strong) - log P(fold|weak))
over poker_player.trajnet.dominance_edges (the penalty train_traj.py --mono uses), plus the worst violated edge.
Spots use an unknown 6-max 100NL table (no player stats).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.cards import CLASS_NAMES, NAME_TO_CLASS  # noqa: E402
from poker_player.predict import GameState, Predictor  # noqa: E402
from poker_player.trajnet import dominance_edges, mono_penalty  # noqa: E402

SPOTS = {"UTG unopened": [], "CO unopened": ["p3 f", "p4 f"], "BTN vs CO open": ["p3 f", "p4 f", "p5 cbr 3"],
         "BB vs BTN open": ["p3 f", "p4 f", "p5 f", "p6 cbr 2.5", "p1 f"],
         "CO vs 3bet": ["p3 f", "p4 f", "p5 cbr 3", "p6 cbr 10", "p1 f", "p2 f"],
         "BTN vs 4bet": ["p3 f", "p4 f", "p5 f", "p6 cbr 2.5", "p1 f", "p2 cbr 9", "p6 cbr 22", "p2 cbr 50"]}
HANDS = ["AA", "KK", "QQ", "JJ", "AKs", "AKo", "77", "JTs", "54s", "K9o", "72o"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["models/traj_v3", "models/traj_v5_mono"])
    ap.add_argument("--sites", nargs="+", default=["ABS", "PTY", "PS"])
    a = ap.parse_args()
    st, wk = dominance_edges()
    for m in a.models:
        P = Predictor(traj_preflop=m)
        tm = P.traj_preflop
        print(f"== {m}")
        print(f"{'site':4s} {'spot':15s} {'viol':>6s} " + " ".join(f"{h:>5s}" for h in HANDS) + "  worst edge")
        tot = 0.0
        for site in a.sites:
            for name, acts in SPOTS.items():
                s = GameState(stakes="100NLH", big_blind=1, small_blind=0.5, players=[{"stack": 100}] * 6,
                              actions=acts, site=site)
                x, *_ = P.features(s)
                lp = torch.log(torch.as_tensor(tm.preflop(x)).float().clamp(min=1e-12))       # 1 x 169 x 3
                v = float(mono_penalty(lp, (st, wk))[0])
                tot += v
                d = lp[0, st, 0] - lp[0, wk, 0]
                k = int(d.argmax())
                fold = lp[0, :, 0].exp()
                worst = f"{CLASS_NAMES[st[k]]}>{CLASS_NAMES[wk[k]]} {float(d[k]):+.2f}" if d[k] > 0 else "-"
                print(f"{site:4s} {name:15s} {v:6.2f} " + " ".join(f"{float(fold[NAME_TO_CLASS[h]]):5.3f}"
                                                                for h in HANDS) + f"  {worst}")
        print(f"total violations {tot:.2f}")


if __name__ == "__main__":
    main()
