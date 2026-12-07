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


def test_showdown_logterm():
    import math

    from poker_player.combos import boards_tensor, combo_index, hand_ranks
    from poker_player.trajnet import ShowModel, showdown_logterm

    board = boards_tensor(["Kh8d4c2s7h"])
    beat = torch.tensor([combo_index("AsKd")])                            # winner: top pair, ace kicker
    show = ShowModel()
    with torch.no_grad():
        show.alpha[4, 2] = 1.0                                            # PS, river called
        show.beta[4, 2] = -8.0                                            # beaten by a category: shown less
    site, cond = torch.tensor([4]), torch.tensor([2])
    hid = showdown_logterm(board, beat, torch.tensor([False]), site, cond, show)[0]
    shw = showdown_logterm(board, beat, torch.tensor([True]), site, cond, show)[0]
    R, ok = hand_ranks(board)
    lose = ok[0] & (R[0] < R[0, combo_index("AsKd")])
    assert torch.isinf(hid[~lose]).all() and torch.isfinite(hid[lose]).all()       # only losing combos possible
    for h in ["6s5s", "8h8s", "KcKs"]:                                    # straight and sets beat AK: not a loser
        assert math.isinf(float(hid[combo_index(h)]))
    assert math.isinf(float(hid[combo_index("AcKc")]))                    # a tie is not a loss
    # KQ (same category, close): s = sigmoid(1); 93 (high card, 1 category below): s = sigmoid(1 - 1)
    kq, k3 = combo_index("KcQd"), combo_index("9c3d")
    assert math.isclose(float(shw[kq]), math.log(1 / (1 + math.exp(-1))), rel_tol=1e-5)
    assert math.isclose(float(shw[k3]), math.log(0.5), rel_tol=1e-5)
    assert math.isclose(float(hid[k3]), math.log(0.5), rel_tol=1e-5)


def test_showdown_term_skips_inconsistent_losers():
    """A shown 'loser' whose cards beat the recorded winner (bad record) must not make the loss infinite."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train_traj import traj_loss

    from poker_player.combos import boards_tensor, combo_index
    from poker_player.trajnet import ShowModel, combo_bits

    class Flat(torch.nn.Module):                      # uniform policy: every action log(1/3) for every combo
        last_pre_lp = None
        last_river = None

        def decision_logp(self, num, cat, facing, pre, board, off, size=None):
            return torch.full((len(num), 1326, 3), -math.log(3.0))

    import math

    board = boards_tensor(["Kh8d4c2s7h"])
    b = dict(num=torch.zeros(2, 1), cat=torch.zeros(2, 1, dtype=torch.long), facing=torch.ones(2, dtype=torch.bool),
             pre=torch.zeros(2, dtype=torch.bool), board=board.repeat(2, 1), y=torch.ones(2, dtype=torch.long),
             seg=torch.tensor([0, 1]), last=torch.tensor([0, 1]), first=torch.tensor([0, 1]),
             combo=torch.tensor([combo_index("6s5s"), -1]), dead=torch.tensor([0, 0]), off=None,
             sd=torch.tensor([2, 2]), beat=torch.tensor([combo_index("AsKd")] * 2), cond=torch.tensor([2, 2]),
             site=torch.tensor([4, 4]), fboard=board.repeat(2, 1))
    m = Flat()
    loss, *_ = traj_loss(m, b, combo_bits("cpu"), show=ShowModel())
    assert torch.isfinite(loss) and m.last_sd_dropped == 1             # the straight "lost" to AK: term dropped


def test_untrained_size_head_reproduces_size_model():
    """sizes=True starts with zero size layers: log P(size | combo) = the size model's log prob for every combo."""
    from poker_player.combos import boards_tensor
    from poker_player.sizing import N_SIZES, valid_mask
    from poker_player.trajnet import TrajNet

    torch.manual_seed(0)
    net = TrajNet(5, [4, 3], hidden=32, layers=1, width=16, sizes=True).eval()
    n = 3
    num, cat = torch.randn(n, 5), torch.zeros(n, 2, dtype=torch.long)
    pre = torch.tensor([True, False, False])
    facing = torch.tensor([True, False, True])
    boards = torch.cat([torch.full((1, 5), -1), boards_tensor(["Kh8d4c2s7h", "Kh8d4c2s7h"])])
    ctx = torch.tensor([0, 1, 2])                                            # preflop, postflop bet, postflop raise
    valid = torch.as_tensor(valid_mask(ctx.numpy()))
    p = torch.rand(n, N_SIZES) * valid
    soff = torch.log((p / p.sum(1, keepdim=True)).clamp(min=1e-8))
    lab = torch.tensor([2, 7, 11])
    with torch.no_grad():
        net.decision_logp(num, cat, facing, pre, boards, None, (torch.arange(n), lab, soff, valid))
    rows, sla = net.last_size_la
    want = soff.gather(1, lab[:, None])
    assert torch.allclose(sla, want.expand(-1, sla.shape[1]), atol=1e-5)
