"""Preflop hand classes: the 169 strategically distinct starting hands.

Index = row * 13 + col on a 13 x 13 grid with ranks 0 (deuce) .. 12 (ace): pairs on the diagonal,
suited hands at (row = high card, col = low card), offsuit at (row = low card, col = high card).
Combos: pair 6, suited 4, offsuit 12 (of 1,326).
"""

from __future__ import annotations

import numpy as np

RANKS = "23456789TJQKA"
N_CLASSES = 169


def _grid() -> tuple[list[str], np.ndarray]:
    names, combos = [""] * N_CLASSES, np.zeros(N_CLASSES)
    for a in range(13):
        for b in range(13):
            i = a * 13 + b
            if a == b:
                names[i], combos[i] = RANKS[a] * 2, 6
            elif a > b:
                names[i], combos[i] = RANKS[a] + RANKS[b] + "s", 4
            else:
                names[i], combos[i] = RANKS[b] + RANKS[a] + "o", 12
    return names, combos


CLASS_NAMES, CLASS_COMBOS = _grid()
CLASS_PRIOR = CLASS_COMBOS / CLASS_COMBOS.sum()  # chance of being dealt each class
NAME_TO_CLASS = {n: i for i, n in enumerate(CLASS_NAMES)}


def hand_class(cards: str) -> int:
    """'AhKh' -> class of AKs, '8sAh' -> A8o, 'TdTc' -> TT. Order of the two cards does not matter."""
    r1, s1, r2, s2 = RANKS.index(cards[0]), cards[1], RANKS.index(cards[2]), cards[3]
    hi, lo = max(r1, r2), min(r1, r2)
    if hi == lo:
        return hi * 13 + hi
    return hi * 13 + lo if s1 == s2 else lo * 13 + hi


def hand_classes(cards) -> np.ndarray:
    """Vectorized over an iterable of 4-char strings; anything else (None, '????') -> -1."""
    out = np.full(len(cards), -1, dtype=np.int16)
    for i, c in enumerate(cards):
        if isinstance(c, str) and len(c) == 4 and "?" not in c:
            out[i] = hand_class(c)
    return out


# ----------------------------------------------------------------------------- showdown-bias correction
def preflop_equity() -> np.ndarray:
    """Equity vs one random hand per class (scripts/compute_preflop_equity.py)."""
    import json
    from pathlib import Path

    eq = json.loads((Path(__file__).with_name("preflop_equity.json")).read_text())
    return np.array([eq[n] for n in CLASS_NAMES])


def strength_z() -> np.ndarray:
    """Equity standardized over dealt hands (mean 0, sd 1, weighted by combos): the h(c) of the selection model."""
    eq = preflop_equity()
    m = (CLASS_PRIOR * eq).sum()
    return (eq - m) / np.sqrt((CLASS_PRIOR * (eq - m) ** 2).sum())


def correct_range(Q, rho, beta=0.0, h=None, offset=None, iters: int = 60):
    """Undo showdown selection on a shown range (torch tensors, rows x 169).

    Model: a hand c that took this action is shown with probability s(c) = sigmoid(alpha + g(c)),
    g(c) = beta * h(c) (+ offset(c), a free per-class term, shape (169,) or (rows, 169)).
    Shown range Q(c) = R(c) s(c) / rho, where rho = P(shown | action, spot) is known. For each row,
    alpha is solved (bisection) so that the corrected range R = Q * rho / s sums to 1, i.e. the average
    shown rate over R equals rho. g = 0 gives R = Q; larger g(c) = hand c was shown more, so R(c) < Q(c).
    Differentiable in beta / offset: a final Newton step gives the implicit gradient of alpha.
    """
    import torch

    rho = rho.clamp(1e-4, 1 - 1e-4)
    target = 1.0 / rho
    g = torch.zeros(Q.shape, dtype=Q.dtype, device=Q.device)
    if h is not None:
        beta = torch.as_tensor(beta, dtype=Q.dtype, device=Q.device).expand(Q.shape[0])
        g = g + beta[:, None] * h[None, :]
    if offset is not None:
        g = g + offset
    with torch.no_grad():
        gd, Qd = g.detach(), Q.detach()
        lo = torch.full_like(rho, -30.0)
        hi = torch.full_like(rho, 30.0)
        for _ in range(iters):
            mid = (lo + hi) / 2
            f = (Qd / torch.sigmoid(mid[:, None] + gd).clamp_min(1e-12)).sum(1)
            need_more = f > target            # sum(Q / s) falls as alpha rises
            lo = torch.where(need_more, mid, lo)
            hi = torch.where(need_more, hi, mid)
        alpha = (lo + hi) / 2
    s = torch.sigmoid(alpha[:, None] + g).clamp_min(1e-12)
    f = (Q / s).sum(1)
    df = -(Q * (1 - s) / s).sum(1)            # d/d alpha of sum(Q / s)
    alpha = alpha - (f - target) / df         # ~0 change in value, carries d alpha / d g
    s = torch.sigmoid(alpha[:, None] + g).clamp_min(1e-12)
    R = Q * rho[:, None] / s
    return R / R.sum(1, keepdim=True)
