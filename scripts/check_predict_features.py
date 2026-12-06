"""Check that the inference API (poker_player.predict) builds the same public features as training.

    python scripts/check_predict_features.py --hands 300

For real hands from the raw .phhs files, every decision is rebuilt through GameState (actions up to that point)
and compared with replay_hand + build_features on the whole hand (the training path), column by column, for the
public feature columns (player stats are excluded: the API uses the values it is given). Also checks that the
acting player pokerkit finds is the one who actually acted.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from poker_player.features import PLAYER_FEATURES, build_features  # noqa: E402
from poker_player.predict import GameState, Predictor  # noqa: E402
from poker_player.replay import replay_hand  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--glob", default="data/raw/handhq/PS-*_100NLH_OBFU/*/*.phhs")
    ap.add_argument("--hands", type=int, default=300)
    ap.add_argument("--players", type=int, default=0, help="only hands with this many players (0 = any)")
    ap.add_argument("--files", type=int, default=5)
    args = ap.parse_args()
    from pokerkit import HandHistory

    P = Predictor()
    cols = [c for c in P.columns[:70] if c not in PLAYER_FEATURES]
    files = sorted(glob.glob(str(ROOT / args.glob)))[:args.files]
    n_hands = n_dec = 0
    bad_cols: dict[str, int] = {}
    errors = []
    for f in files:
        with open(f, "rb") as fh:
            hands = list(HandHistory.load_all(fh))
        for hh in hands:
            if n_hands >= args.hands:
                break
            stacks = [float(x) for x in hh.starting_stacks]
            blinds = [float(x) for x in hh.blinds_or_straddles]
            antes = [float(x) for x in (hh.antes or [0] * len(stacks))]
            if not np.isfinite(stacks).all() or any(blinds[2:]) or len(set(antes)) > 1:
                continue
            n = len(stacks)
            if args.players and n != args.players:
                continue
            acts = [a for a in hh.actions if a.split()[1] in ("f", "cc", "cbr", "db", "dh")]
            rows = replay_hand(acts, stacks, blinds, antes, hand_id="x")
            if not rows:
                continue
            df = pd.DataFrame(rows).assign(site="PS", stakes="100NLH", seat_count=np.nan, date="", player="p")
            T = build_features(df)
            for c in T.columns:
                if T[c].dtype.name == "category":
                    codes = T[c].cat.codes.astype("float32")
                    T[c] = codes.where(codes >= 0, np.nan)
            k = 0
            for j, a in enumerate(acts):
                p = a.split()
                if p[0] == "d":
                    continue
                state = GameState(site="PS", stakes="100NLH", big_blind=blinds[1], small_blind=blinds[0],
                                  ante=antes[0], players=[{"stack": s} for s in stacks],
                                  actions=[x for x in acts[:j] if not x.startswith("d dh")])
                try:
                    x, row, st, i = P.features(state)
                except ValueError as e:
                    errors.append(f"{f}: {a}: {e}")
                    k += 1
                    continue
                if i != int(p[0][1:]) - 1:
                    errors.append(f"{f}: actor p{i + 1} but p{p[0][1:]} acted")
                api = pd.Series(x[0, [P.columns.index(c) for c in cols]], index=cols)
                ref = T.iloc[k][cols].astype(float)
                diff = ~(np.isclose(api.to_numpy(float), ref.to_numpy(float), atol=1e-4, equal_nan=True))
                for c in np.array(cols)[diff]:
                    bad_cols[c] = bad_cols.get(c, 0) + 1
                k += 1
                n_dec += 1
            n_hands += 1
        if n_hands >= args.hands:
            break
    print(f"{n_hands} hands, {n_dec} decisions compared, {len(cols)} public columns")
    print("mismatching columns (decisions):", bad_cols or "none")
    print(f"errors: {len(errors)}")
    for e in errors[:10]:
        print("  ", e)


if __name__ == "__main__":
    main()
