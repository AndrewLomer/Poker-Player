import torch

from poker_player.cards import NAME_TO_CLASS
from poker_player.trajnet import dominance_edges, mono_penalty


def test_dominance_edges():
    st, wk = dominance_edges()
    E = set(zip(st.tolist(), wk.tolist()))
    c = NAME_TO_CLASS
    for a, b in [("AA", "KK"), ("AA", "AKs"), ("AKs", "AKo"), ("AKs", "KQs"), ("AKo", "AQo"), ("65s", "54s"),
                 ("A5s", "A4s")]:
        assert (c[a], c[b]) in E, (a, b)
    for a, b in [("A6s", "A5s"), ("64s", "54s"), ("AKo", "QQ")]:       # not ordered
        assert (c[a], c[b]) not in E, (a, b)
    assert len(E) == len(st)


def test_mono_penalty():
    edges = dominance_edges()
    lp = torch.log(torch.full((2, 169, 3), 1 / 3))
    assert torch.allclose(mono_penalty(lp, edges), torch.zeros(2))
    lp[1, NAME_TO_CLASS["AA"], 0] = lp[1, NAME_TO_CLASS["KK"], 0] + 0.5     # AA folds more than KK (and AKs)
    pen = mono_penalty(lp, edges)
    assert pen[0] == 0 and torch.isclose(pen[1], torch.tensor(1.0))
