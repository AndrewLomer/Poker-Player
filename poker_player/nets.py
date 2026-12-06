"""Network and preprocessing classes shared by training scripts and inference (poker_player.predict).

Prep: feature preprocessing for the torch models (state saved in each model's meta.json "prep").
PolicyNet: preflop card-conditional policy pi(fold, call/check, raise | hand class, spot) + shown-rate model
(scripts/train_policy.py; models/policy_v4).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from poker_player.cards import N_CLASSES, strength_z


class Prep:
    """Numeric: signed log1p, standardize, NaN -> 0 plus a missing flag. Categorical: code + 1 (0 = NaN)."""

    def __init__(self, X: np.ndarray, columns: list[str], categories: dict):
        self.cat_idx = [columns.index(c) for c in categories if c in columns and c != "street"]
        self.cat_sizes = [len(categories[columns[i]]) + 1 for i in self.cat_idx]
        skip = set(self.cat_idx) | {columns.index("street")}
        self.num_idx = [i for i in range(len(columns)) if i not in skip]
        Z = self._log(X[:, self.num_idx])
        empty = np.isnan(Z).all(0)  # e.g. board features on preflop-only data: mean 0, sd 1
        Zf = np.where(empty, 0.0, Z)
        self.mean = np.where(empty, 0.0, np.nanmean(Zf, 0))
        self.std = np.where(empty, 1.0, np.nanstd(Zf, 0) + 1e-6)
        self.miss_idx = [j for j in range(len(self.num_idx)) if np.isnan(Z[:, j]).any()]

    @staticmethod
    def _log(Z):
        Z = np.sign(Z) * np.log1p(np.abs(Z))
        return np.where(np.isfinite(Z), Z, np.nan)  # inf (e.g. to_call / pot with pot 0) = missing

    def __call__(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, std = np.asarray(self.mean, float), np.asarray(self.std, float)
        bad = ~(np.isfinite(mean) & np.isfinite(std))  # older fits (cards_v1): such a column was always missing
        Z = (self._log(X[:, self.num_idx]) - np.where(bad, 0.0, mean)) / np.where(bad, 1.0, std)
        Z[:, bad] = np.nan
        miss = np.isnan(Z[:, self.miss_idx]).astype(np.float32)
        num = np.concatenate([np.nan_to_num(Z, nan=0.0), miss], 1).astype(np.float32)
        cat = np.nan_to_num(X[:, self.cat_idx], nan=-1).astype(np.int64) + 1
        return num, cat

    @classmethod
    def from_state(cls, state: dict) -> "Prep":
        """Rebuild from Prep.state() (a model's meta.json "prep")."""
        p = cls.__new__(cls)
        for k, v in state.items():
            setattr(p, k, np.asarray(v) if k in ("mean", "std") else v)
        return p

    def state(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in vars(self).items()}


SPOTS = ["unopened", "facing 1 raise", "facing 2+ raises", "BB option"]


def spot_of(X, cols) -> np.ndarray:
    facing = X[:, cols.index("facing_bet")] > 0
    r = np.minimum(X[:, cols.index("raises_this_street")], 2).astype(int)
    return np.where(~facing, 3, np.where(r == 0, 0, np.where(r == 1, 1, 2))).astype(np.int64)


class PolicyNet(nn.Module):
    def __init__(self, n_num: int, cat_sizes: list[int], hidden: int = 512, layers: int = 3, emb: int = 8,
                 g_form: str = "free"):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(s, emb) for s in cat_sizes)
        blocks, d = [], n_num + emb * len(cat_sizes)
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1)]
            d = hidden
        self.body = nn.Sequential(*blocks)
        self.pol = nn.Linear(hidden, N_CLASSES * 3)
        self.sel = nn.Linear(hidden, 2)                         # alpha for call/check, raise
        # per-class selection offset: "free" = 169 values per spot x action, "strength" = slope x strength z(c),
        # "both" = slope x z(c) + free values
        self.g = nn.Parameter(torch.zeros(len(SPOTS), 2, N_CLASSES), requires_grad=g_form != "strength")
        self.beta = nn.Parameter(torch.zeros(len(SPOTS), 2), requires_grad=g_form != "free")
        self.register_buffer("z", torch.tensor(strength_z(), dtype=torch.float32))

    def offsets(self) -> torch.Tensor:
        """Effective per-class selection offset, spots x 2 x 169."""
        return self.g + self.beta[:, :, None] * self.z

    def forward(self, num, cat, spot):
        z = self.body(torch.cat([num] + [e(cat[:, i]) for i, e in enumerate(self.embs)], 1)).float()
        logpi = F.log_softmax(self.pol(z).view(-1, N_CLASSES, 3), dim=2)   # B x 169 x 3
        logit_s = self.sel(z)[:, :, None] + self.offsets()[spot]         # B x 2 x 169
        return logpi, logit_s
