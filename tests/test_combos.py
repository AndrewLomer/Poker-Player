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


def _card(i):
    from poker_player.combos import RANKS, SUITS

    return RANKS[i // 4] + SUITS[i % 4]


def test_hand_ranks_match_pokerkit():
    """Order of every pair of sampled combos on each board = pokerkit's StandardHighHand order (incl. ties)."""
    import random
    import warnings

    import torch
    from pokerkit import StandardHighHand

    from poker_player.combos import COMBO_CARDS, boards_tensor, hand_ranks

    rng = random.Random(0)
    boards = ["".join(_card(c) for c in rng.sample(range(52), 5)) for _ in range(60)]
    boards += ["Ah2c3d4s9h", "5h6h7h8h2c", "KhKdKcKs2d", "9s9h4c4d2s", "8c8d8h5s5c", "AsKsQsJsTs", "2h3h4h5h7c",
               "TcJdQhKsAc", "7c7d3h3s2h", "6s6h6c2d2c"]
    R, ok = hand_ranks(boards_tensor(boards))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b, board in enumerate(boards):
            ks = [k for k in rng.sample(range(1326), 400) if ok[b, k]][:35]
            hands = {k: StandardHighHand.from_game(_card(COMBO_CARDS[k][0]) + _card(COMBO_CARDS[k][1]), board) for k in ks}
            for i, x in enumerate(ks):
                for y in ks[i + 1:]:
                    ours = int(torch.sign(R[b, x] - R[b, y]))
                    theirs = (hands[x] > hands[y]) - (hands[x] < hands[y])
                    assert ours == theirs, (board, _card(COMBO_CARDS[x][0]) + _card(COMBO_CARDS[x][1]),
                                            _card(COMBO_CARDS[y][0]) + _card(COMBO_CARDS[y][1]))


def test_hand_ranks_special_cases():
    from poker_player.combos import boards_tensor, combo_index, hand_ranks

    def r(board, hole):
        R, _ = hand_ranks(boards_tensor([board]))
        return int(R[0, combo_index(hole)])

    assert r("Ah2c3d4s9h", "5c6d") > r("Ah2c3d4s9h", "5c8d") > r("Ah2c3d4s9h", "KcKd")   # 6-high > wheel > pair
    assert r("9s9h4c4d2s", "AcAd") > r("9s9h4c4d2s", "KcKd") > r("9s9h4c4d2s", "AcQd")   # third pair plays as kicker
    assert r("9s9h4c4d2s", "KcQd") == r("9s9h4c4d2s", "KdQc")                             # split pot
    assert r("8c8d8h5s5c", "5d5h") > r("8c8d8h5s5c", "AhAd") > r("8c8d8h5s5c", "5d2c")   # quad 5s > 8s full of As > of 5s
    assert r("KhKdKcKs2d", "AhQd") == r("KhKdKcKs2d", "AcAd")                             # quads, ace kicker both
    assert r("2h3h4h5h7c", "6h8d") > r("2h3h4h5h7c", "AhKh")                              # 6-high SF > wheel SF
