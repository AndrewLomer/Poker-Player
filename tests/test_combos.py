import numpy as np
import torch

from poker_player.combos import COMBO_CARDS, N_COMBOS, RANKS, SUITS, boards_tensor, combo_features, combo_index
from poker_player.handstrength import hand_features


def name(c):
    return RANKS[c // 4] + SUITS[c % 4]


def test_combo_index_roundtrip():
    assert N_COMBOS == 1326
    for k in [0, 1, 500, 1325]:
        a, b = COMBO_CARDS[k]
        assert combo_index(name(a) + name(b)) == k == combo_index(name(b) + name(a))


def test_matches_pure_python_on_random_boards():
    rng = np.random.default_rng(0)
    boards = []
    for n in [3, 4, 5] * 20:
        boards.append("".join(name(c) for c in rng.choice(52, n, replace=False)))
    boards += ["Kh7h2s", "JcJd2s", "Kh9h5h3h7c", "Th7s2h", "7h8h9hTh2c"]
    F, ok = combo_features(boards_tensor(boards))
    F, ok = F.numpy(), ok.numpy()
    for i, b in enumerate(boards):
        for k in rng.choice(N_COMBOS, 150, replace=False):
            a, c = COMBO_CARDS[k]
            hole = name(a) + name(c)
            clash = hole[:2] in b or hole[2:] in b
            assert ok[i, k] == (not clash)
            if clash:
                continue
            want = np.array(hand_features(hole, b), np.float32)
            assert np.allclose(F[i, k], want, equal_nan=True), (hole, b, F[i, k], want)
