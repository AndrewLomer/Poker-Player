from poker_player.cards import CLASS_COMBOS, CLASS_NAMES, CLASS_PRIOR, N_CLASSES, hand_class, hand_classes


def test_hand_class_names_and_order():
    assert CLASS_NAMES[hand_class("AhKh")] == "AKs"
    assert CLASS_NAMES[hand_class("8sAh")] == "A8o" and hand_class("8sAh") == hand_class("Ah8s")
    assert CLASS_NAMES[hand_class("TdTc")] == "TT"
    assert CLASS_NAMES[hand_class("2c7d")] == "72o"


def test_grid_is_complete():
    assert len(set(CLASS_NAMES)) == N_CLASSES and CLASS_COMBOS.sum() == 1326
    assert abs(CLASS_PRIOR.sum() - 1) < 1e-12


def test_hand_classes_vectorized_unknown():
    assert hand_classes(["AhKh", None, "????", "2c2d"]).tolist() == [hand_class("AhKh"), -1, -1, hand_class("2c2d")]


def test_preflop_equity_order():
    from poker_player.cards import NAME_TO_CLASS, preflop_equity, strength_z
    eq = preflop_equity()
    assert eq[NAME_TO_CLASS["AA"]] > eq[NAME_TO_CLASS["KK"]] > eq[NAME_TO_CLASS["AKs"]] > eq[NAME_TO_CLASS["72o"]]
    z = strength_z()
    assert abs((CLASS_PRIOR * z).sum()) < 1e-9 and abs((CLASS_PRIOR * z**2).sum() - 1) < 1e-9


def test_correct_range_properties():
    import numpy as np
    import torch

    from poker_player.cards import correct_range, strength_z
    h = torch.tensor(strength_z(), dtype=torch.float32)
    rng = np.random.default_rng(0)
    Q = torch.tensor(rng.dirichlet(np.ones(N_CLASSES), size=4), dtype=torch.float32)
    rho = torch.tensor([0.1, 0.2, 0.5, 0.94])
    assert torch.allclose(correct_range(Q, rho, 0.0, h), Q, atol=1e-5)            # no selection -> unchanged
    R = correct_range(Q, rho, 1.0, h)
    assert torch.allclose(R.sum(1), torch.ones(4), atol=1e-5)
    # mean shown rate over the corrected range equals rho (alpha solved per row)
    s = (Q * rho[:, None]) / R
    assert torch.allclose((R * s).sum(1), rho, atol=1e-3)
    # beta > 0: strong hands were over-shown, so correction moves mass toward weak hands
    assert ((R - Q) * h).sum(1).lt(0).all()
    # high shown rate leaves little room for selection: smaller change than at low rho
    assert (R[3] - Q[3]).abs().sum() < (R[0] - Q[0]).abs().sum()


def test_correct_range_offset_and_gradient():
    import numpy as np
    import torch

    from poker_player.cards import correct_range, strength_z
    h = torch.tensor(strength_z(), dtype=torch.float32)
    Q = torch.tensor(np.random.default_rng(1).dirichlet(np.ones(N_CLASSES), size=3), dtype=torch.float32)
    rho = torch.tensor([0.15, 0.3, 0.6])
    # an offset equal to beta * h is the same model
    assert torch.allclose(correct_range(Q, rho, 0.7, h), correct_range(Q, rho, offset=0.7 * h), atol=1e-5)
    # raising one class's offset (shown more) lowers its corrected share; gradient matches finite difference
    g = torch.zeros(N_CLASSES, requires_grad=True)
    correct_range(Q, rho, offset=g)[:, 5].sum().backward()
    e = torch.zeros(N_CLASSES)
    e[5] = 1e-2
    fd = (correct_range(Q, rho, offset=e)[:, 5].sum() - correct_range(Q, rho, offset=-e)[:, 5].sum()) / 2e-2
    assert g.grad[5] < 0 and torch.isclose(g.grad[5], fd, rtol=2e-2)


def test_monotone_fold_penalty():
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "scripts")
    from train_policy import MonotoneFold

    from poker_player.cards import NAME_TO_CLASS, strength_z

    mono = MonotoneFold(1.5, "cpu")
    z = torch.tensor(strength_z(), dtype=torch.float32)
    fold = torch.sigmoid(-2 * z)                       # folds fall with strength: no penalty
    logpi = torch.log(torch.stack([fold, (1 - fold) / 2, (1 - fold) / 2], 1))[None]
    assert mono(logpi).item() == 0
    bad = fold.clone()
    bad[NAME_TO_CLASS["AA"]] = 0.5                     # AA folding more than 72o -> penalized
    logpi_bad = torch.log(torch.stack([bad, (1 - bad) / 2, (1 - bad) / 2], 1))[None].requires_grad_()
    pen = mono(logpi_bad)
    assert pen.item() > 0
    pen.backward()
    assert logpi_bad.grad[0, NAME_TO_CLASS["AA"], 0] > 0   # pushes AA's fold down
    weak = [c for c in range(169) if c != NAME_TO_CLASS["AA"]]
    assert (logpi_bad.grad[0, weak, 0] == 0).all()          # never pushes a weaker hand to fold more
    # within the margin (JJ vs AKo, gap ~1.2 sd) nothing is enforced
    near = fold.clone()
    near[NAME_TO_CLASS["JJ"]] = fold[NAME_TO_CLASS["AKo"]] + 0.01
    logpi_near = torch.log(torch.stack([near, (1 - near) / 2, (1 - near) / 2], 1))[None]
    assert mono(logpi_near).item() == 0 and np.isfinite(pen.item())
