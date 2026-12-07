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


def test_river_mono_penalty():
    from poker_player.trajnet import river_mono_penalty

    cat = torch.tensor([[0, 1, 1, 2, 4]])
    ok = torch.tensor([[True, True, True, True, True]])
    f = torch.log(torch.tensor([[0.9, 0.3, 0.1, 0.05, 0.02]]))          # monotone: no penalty
    lp = torch.stack([f, f, f], -1)
    assert torch.allclose(river_mono_penalty(lp, cat, ok), torch.zeros(1))
    f2 = torch.log(torch.tensor([[0.9, 0.3, 0.1, 0.2, 0.02]]))         # two pair folds 0.2 > best pair 0.1
    lp2 = torch.stack([f2, f2, f2], -1)
    assert torch.isclose(river_mono_penalty(lp2, cat, ok), torch.log(torch.tensor([2.0])), atol=1e-5).all()
    ok2 = ok.clone()
    ok2[0, 2] = False                                                   # impossible combos are ignored
    assert torch.allclose(river_mono_penalty(lp2, cat, ok2), torch.zeros(1))
