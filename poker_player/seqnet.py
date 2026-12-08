"""Neural main model: P(fold, check/call, bet/raise | public state) from the flat features (features_v4, as the
LightGBM main model) plus, optionally, the hand's action history as a token sequence (scripts/build_seq_tokens.py).

    logits = out(gelu(h + S s)) [+ offset]

h = MLP over the flat features (Prep: numerics + category embeddings), s = a small transformer over the last L action
tokens (position, action, street, actor-is-hero, log raise-to, chips added / pot), pooled at the last token and by
mean. With `offset` (main-model log-probabilities) the network learns only a residual; `out` starts at zero, so an
untrained model with an offset equals the main model.
"""

from __future__ import annotations

import torch
from torch import nn

N_POS, N_ACT, N_STREET = 13, 6, 4


class SeqEncoder(nn.Module):
    def __init__(self, L: int = 24, d: int = 64, layers: int = 2, heads: int = 4):
        super().__init__()
        self.pos = nn.Embedding(N_POS, d)
        self.act = nn.Embedding(N_ACT, d)
        self.street = nn.Embedding(N_STREET, d)
        self.hero = nn.Embedding(2, d)
        self.idx = nn.Embedding(L, d)
        self.amt = nn.Linear(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.d = d

    def forward(self, tok: torch.Tensor, amt: torch.Tensor) -> torch.Tensor:
        """tok (B, L, 4) int, amt (B, L, 2) float -> (B, 2d). Right-aligned; position id 0 = padding."""
        B, L, _ = tok.shape
        tok = tok.long()
        pad = tok[..., 0] == 0
        z = (self.pos(tok[..., 0]) + self.act(tok[..., 1]) + self.street(tok[..., 2]) + self.hero(tok[..., 3])
             + self.idx.weight[None, :L] + self.amt(amt.float()))
        empty = pad.all(1)
        pad = pad.clone()
        pad[empty, -1] = False                        # all-padding rows (first decision): attend to one slot
        z = self.norm(self.enc(z, src_key_padding_mask=pad))
        keep = (~pad).unsqueeze(-1).float()
        mean = (z * keep).sum(1) / keep.sum(1).clamp(min=1)
        out = torch.cat([z[:, -1], mean], 1)
        return out.masked_fill(empty[:, None], 0.0)


class SeqNet(nn.Module):
    def __init__(self, n_num: int, cat_sizes: list[int], hidden: int = 512, layers: int = 3, emb: int = 8,
                 seq: bool = True, d: int = 64, seq_layers: int = 2, L: int = 24):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(s, emb) for s in cat_sizes)
        blocks, k = [], n_num + emb * len(cat_sizes)
        for _ in range(layers):
            blocks += [nn.Linear(k, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1)]
            k = hidden
        self.body = nn.Sequential(*blocks)
        self.seq = SeqEncoder(L, d, seq_layers) if seq else None
        self.S = nn.Linear(2 * d, hidden) if seq else None
        self.out = nn.Linear(hidden, 3)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, num, cat, tok=None, amt=None, offset=None) -> torch.Tensor:
        """Log-probabilities (B, 3)."""
        x = torch.cat([num] + [e(cat[:, j]) for j, e in enumerate(self.embs)], 1)
        h = self.body(x)
        if self.seq is not None:
            h = h + self.S(self.seq(tok, amt))
        logits = self.out(nn.functional.gelu(h)).float()
        if offset is not None:
            logits = logits + offset.float()
        return torch.log_softmax(logits, 1)
