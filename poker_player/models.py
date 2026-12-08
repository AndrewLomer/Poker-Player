"""Loaders for the trained models, for inference. All take feature matrices in the column order of the model's
meta.json (features_v4 columns, plus the 8 hero sizing columns for the size models).

    MainModel      models/main          P(fold, call/check, raise | x)                      LightGBM
    SeqMainModel   models/seq_B2        P(fold, call/check, raise | x, action sequence)     MLP + transformer
    Policy         models/policy_v4     P(fold, call/check, raise | hand class, x), preflop  torch MLP + premium rule
    SizeModel      models/sizing_v2     P(size bucket | x, bet/raise)                        LightGBM
    CardSizer      models/sizing_cards_v1  P(size bucket | hand class, x), preflop           tilt of SizeModel
    PostCardSizer  models/sizing_cards_post_v1  P(size bucket | hand strength, x), postflop  tilt, no rescale
    TrajModel      models/traj_v9_sizes   P(fold, call/check, raise | hole cards, x), all streets  latent-card torch net

CardSizer (the preflop card fix): two LightGBM models fit on SHOWN preflop raises, with and without the hand
class, give a tilt r(k, c, x) = P_cards(k | c, x, shown) / P_public(k | x, shown). Selection that depends on the
size but not the cards (all-ins are shown far more often) cancels in the ratio. The tilt is applied to SizeModel,
then, where the raising range is known (a player's first preflop decision: range = dealing odds x policy raise
probability), rescaled by iterative proportional fitting so that the range-weighted average over hands gives
back SizeModel's P(k | x) exactly. Elsewhere each hand's tilted distribution is just renormalized.
Not identified by the data: selection that depends on cards AND size together.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from poker_player.cards import CLASS_PRIOR, N_CLASSES

ROOT = Path(__file__).resolve().parents[1]


def _path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


class MainModel:
    def __init__(self, path="models/main"):
        import lightgbm as lgb

        self.path = _path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.booster = lgb.Booster(model_file=str(self.path / "model.txt"))
        self.columns = self.booster.feature_name()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """n x 3: fold, call/check, raise (fold is impossible when not facing a bet: callers handle that)."""
        return self.booster.predict(np.asarray(X, np.float32)[:, :len(self.columns)])


class SeqMainModel:
    """Neural main model (poker_player/seqnet.py): flat features plus the hand's action history as tokens."""

    def __init__(self, path="models/seq_B2", device: str | None = None):
        import torch

        from poker_player.nets import Prep
        from poker_player.seqnet import SeqNet

        self.torch = torch
        self.path = _path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.columns, a = self.meta["columns"], self.meta["args"]
        assert not a["main_offset"], "models trained with --main-offset need the main model's log-probs"
        self.prep = Prep.from_state(self.meta["prep"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = SeqNet(self.meta["n_num"], self.prep.cat_sizes, a["hidden"], a["layers"], seq=not a["no_seq"],
                          d=a["d"], seq_layers=a["seq_layers"], L=self.meta["L"])
        self.net.load_state_dict(torch.load(self.path / "model.pt", map_location="cpu"))
        self.net.to(self.device).eval()

    def predict(self, X: np.ndarray, histories: list[str], positions: list[str]) -> np.ndarray:
        """n x 3: fold, call/check, raise. histories / positions as in the decision rows ("HJ:F CO:R3.0 / ...")."""
        from poker_player.seqnet import parse

        torch, dev = self.torch, self.device
        num, cat = self.prep(np.asarray(X, np.float32)[:, :len(self.columns)])
        T, A = zip(*(parse(h, p) for h, p in zip(histories, positions)))
        with torch.no_grad():
            lp = self.net(torch.from_numpy(num).to(dev), torch.from_numpy(cat).to(dev),
                          torch.from_numpy(np.stack(T)).to(dev), torch.from_numpy(np.stack(A)).to(dev))
        return lp.exp().cpu().numpy().astype(float)


class Policy:
    def __init__(self, path="models/policy_v4", device: str | None = None, premium_rule: bool = True):
        import torch

        from poker_player.nets import PolicyNet, Prep

        self.torch = torch
        self.path = _path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.columns, self.premium_rule = self.meta["columns"], premium_rule
        self.prep = Prep.from_state(self.meta["prep"])
        a = self.meta["args"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = PolicyNet(self.meta["n_num"], self.prep.cat_sizes, a["hidden"], a["layers"])
        state = torch.load(self.path / "model.pt", map_location="cpu")
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        assert not unexpected and set(missing) <= {"beta", "z"}, (missing, unexpected)  # older fits: no beta
        self.net.to(self.device).eval()

    def predict(self, X: np.ndarray, bs: int = 16384) -> np.ndarray:
        """n x 169 x 3 (fold, call/check, raise) for every hand class; premium rule applied."""
        from poker_player.nets import spot_of
        from poker_player.policy import apply_premium_rule, premium_rule_rows

        torch = self.torch
        X = np.asarray(X, np.float32)[:, :len(self.columns)]
        out = []
        with torch.no_grad():
            for i in range(0, len(X), bs):
                num, cat = self.prep(X[i:i + bs])
                spot = spot_of(X[i:i + bs], self.columns)
                lp, _ = self.net(torch.from_numpy(num).to(self.device), torch.from_numpy(cat).to(self.device),
                                 torch.from_numpy(spot).to(self.device))
                out.append(lp.exp().float().cpu().numpy())
        pi = np.concatenate(out) if out else np.zeros((0, N_CLASSES, 3), np.float32)
        if self.premium_rule:
            pi = apply_premium_rule(pi, premium_rule_rows(X, self.columns))
        return pi

    @staticmethod
    def raise_range(pi: np.ndarray) -> np.ndarray:
        """n x 169: P(hand class | raises), valid on a player's FIRST preflop decision (prior = dealing odds)."""
        w = CLASS_PRIOR[None, :] * pi[:, :, 2]
        return w / w.sum(1, keepdims=True)


class SizeModel:
    def __init__(self, path="models/sizing_v2"):
        import lightgbm as lgb

        self.path = _path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.columns = self.meta["features"]
        self.booster = lgb.Booster(model_file=str(self.path / "model.txt"))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """n x 15 size buckets (poker_player.sizing.SIZE_CLASSES), impossible buckets zeroed."""
        from poker_player.sizing import context, renormalize

        X = np.asarray(X, np.float32)
        c = self.columns
        ctx = context(X[:, c.index("street")] == 0, X[:, c.index("facing_bet")] > 0)
        return renormalize(self.booster.predict(X), ctx)


def ipf(P: np.ndarray, R: np.ndarray, r: np.ndarray, iters: int = 200, tol: float = 1e-7) -> np.ndarray:
    """Per row: find M[c, k] proportional to R[c] * P[k] * r[c, k] with row sums R and column sums P.
    P: n x K, R: n x C, r: n x C x K (>= 0). Returns n x C x K, each hand's distribution over k."""
    M = R[:, :, None] * P[:, None, :] * r
    for _ in range(iters):
        M *= (R / np.maximum(M.sum(2), 1e-300))[:, :, None]
        col = M.sum(1)
        M *= np.where(col > 0, P / np.maximum(col, 1e-300), 0.0)[:, None, :]
        if np.abs(M.sum(2) - R).max() < tol:
            break
    return M / np.maximum(M.sum(2, keepdims=True), 1e-300)


class CardSizer:
    def __init__(self, path="models/sizing_cards_v1", base: SizeModel | None = None):
        import lightgbm as lgb

        self.path = _path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.columns = self.meta["columns"]
        self.public = lgb.Booster(model_file=str(self.path / "public.txt"))
        self.cards = lgb.Booster(model_file=str(self.path / "cards.txt"))
        self.base = base or SizeModel(self.meta["base"])

    def tilt(self, X: np.ndarray, chunk: int = 2000) -> np.ndarray:
        """n x 169 x 15: P_cards(k | c, x, shown) / P_public(k | x, shown); 0 where P_public is 0."""
        from poker_player.sizing import card_features

        X = np.asarray(X, np.float32)
        out = np.empty((len(X), N_CLASSES, self.public.num_model_per_iteration()), np.float64)
        cf = card_features(np.arange(N_CLASSES))
        for i in range(0, len(X), chunk):
            x = X[i:i + chunk]
            pub = self.public.predict(x)                                            # m x K
            big = np.hstack([np.repeat(x, N_CLASSES, 0), np.tile(cf, (len(x), 1))])
            crd = self.cards.predict(big).reshape(len(x), N_CLASSES, -1)
            out[i:i + chunk] = np.where(pub[:, None, :] > 0, crd / np.maximum(pub[:, None, :], 1e-12), 0.0)
        return out

    def predict(self, X: np.ndarray, R: np.ndarray | None = None, rescale: bool = True) -> np.ndarray:
        """Preflop bet/raise rows. n x 169 x 15: P(size bucket | hand class, x).
        R: n x 169 raising range (Policy.raise_range) for rows where it is valid, NaN rows where it is not.
        rescale=False skips the fitting (tilt + renormalize only)."""
        X = np.asarray(X, np.float32)
        assert (X[:, self.columns.index("street")] == 0).all(), "CardSizer is preflop only"
        P = self.base.predict(X)
        r = self.tilt(X) * (P[:, None, :] > 0)
        out = P[:, None, :] * r
        out /= np.maximum(out.sum(2, keepdims=True), 1e-300)
        if rescale and R is not None:
            ok = np.isfinite(R).all(1)
            if ok.any():
                out[ok] = ipf(P[ok], R[ok], r[ok])
        return out


class PostCardSizer:
    """Postflop card fix for sizes (models/sizing_cards_post_v1, from scripts/sizing_cards_probe_postflop.py).
    Same tilt as CardSizer, r(k | hand, x) = P_cards(k | hand strength, hand class, x, shown) / P_public(k | x, shown),
    applied to SizeModel and renormalized. NO rescaling: the postflop range is unknown. Selection that depends on the
    size alone cancels; selection on cards AND size (big bluffs get folded to and are never shown) does not, so the
    strength of the tilt is uncertain. `strength` (0..1) shrinks the log-tilt; r is clipped to [1/clip, clip]."""

    def __init__(self, path="models/sizing_cards_post_v1", base: SizeModel | None = None, strength: float = 1.0,
                 clip: float = 5.0):
        import lightgbm as lgb

        self.path = _path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.columns = self.meta["public_columns"]               # = SizeModel columns
        self.public = lgb.Booster(model_file=str(self.path / "public.txt"))
        self.cards = lgb.Booster(model_file=str(self.path / "cards.txt"))
        self.base = base or SizeModel(self.meta.get("base", "models/sizing_v2"))
        assert self.base.columns == self.columns
        self.strength, self.clip = strength, clip

    def tilt(self, X: np.ndarray, hs: np.ndarray, cls: np.ndarray) -> np.ndarray:
        """n x 15 tilt for the given rows (sizing_v2 columns), hand-strength rows (HS_COLS) and hand classes."""
        from poker_player.sizing import card_features

        X = np.asarray(X, np.float32)
        pub = self.public.predict(X)
        crd = self.cards.predict(np.hstack([X, np.asarray(hs, np.float32), card_features(np.asarray(cls))]))
        r = np.where(pub > 0, crd / np.maximum(pub, 1e-12), 0.0)
        r = np.where(r > 0, np.clip(r, 1 / self.clip, self.clip), 0.0)
        return np.where(r > 0, r ** self.strength, 0.0)

    def predict(self, X: np.ndarray, hs: np.ndarray, cls: np.ndarray) -> np.ndarray:
        """Postflop bet/raise rows: n x 15 P(size bucket | hero's cards, board, x)."""
        X = np.asarray(X, np.float32)
        assert (X[:, self.columns.index("street")] > 0).all(), "PostCardSizer is postflop only"
        P = self.base.predict(X)
        out = P * self.tilt(X, hs, cls)
        return out / np.maximum(out.sum(1, keepdims=True), 1e-300)


class TrajModel:
    """Latent-card whole-hand policy (models/traj_v9_sizes, scripts/train_traj.py): pi(fold, check/call, bet/raise | hero's
    cards, x) on every street. With --main-offset fits the main model's log probabilities are a fixed logit offset, so
    the main model is needed too. Trained on all six sites; on PS/FTP/IPN, where showdown losers' cards are often
    hidden, with the showdown-outcome likelihood (train_traj.py --showdown)."""

    def __init__(self, path="models/traj_v9_sizes", main: MainModel | None = None, device: str | None = None):
        import torch

        from poker_player.nets import Prep
        from poker_player.trajnet import TrajNet

        self.torch = torch
        self.path = _path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        a = self.meta["args"]
        self.columns = self.meta["columns"]
        self.prep = Prep.from_state(self.meta["prep"])
        self.main = (main or MainModel(a["main"])) if a.get("main_offset") else None
        self.device = device or "cpu"
        self.net = TrajNet(self.meta["n_num"], self.prep.cat_sizes, a["hidden"], a["layers"], a["width"],
                           sizes=a.get("sizes", False))
        self.net.load_state_dict(torch.load(self.path / "model.pt", map_location="cpu"))
        self.net.to(self.device).eval()

    def _encode(self, X):
        torch = self.torch
        X = np.asarray(X, np.float32)[:, :len(self.columns)]
        num, cat = self.prep(X)
        num, cat = torch.from_numpy(num).to(self.device), torch.from_numpy(cat).to(self.device)
        off = None
        if self.main is not None:
            off = torch.from_numpy(np.log(np.clip(self.main.predict(X), 1e-8, 1)).astype(np.float32)).to(self.device)
        facing = torch.from_numpy(X[:, self.columns.index("facing_bet")] > 0).to(self.device)
        a, base = self.net.encode_x(num, cat)
        return a, base, off, facing

    def preflop(self, X: np.ndarray) -> np.ndarray:
        """n x 169 x 3 for every hand class (preflop rows)."""
        with self.torch.no_grad():
            a, base, off, facing = self._encode(X)
            lp = self.net.logp(a, base, self.net.preflop_card_enc(self.device), facing, off)
        return lp.exp().cpu().numpy().astype(float)

    def predict(self, X: np.ndarray, hole: list[str], boards: list[str | None]) -> np.ndarray:
        """n x 3 for known hole cards ('AhKd') and the board at each decision ('' / None preflop)."""
        from poker_player.cards import hand_class
        from poker_player.combos import boards_tensor, combo_index, combo_features
        from poker_player.trajnet import card_numeric, combo_classes

        torch = self.torch
        out = np.zeros((len(hole), 3))
        street = np.asarray(X, np.float32)[:, self.columns.index("street")]
        pre = street == 0
        if pre.any():
            P = self.preflop(np.asarray(X)[pre])
            out[pre] = P[np.arange(pre.sum()), [hand_class(h) for i, h in enumerate(hole) if pre[i]]]
        post = np.flatnonzero(~pre)
        if len(post):
            with torch.no_grad():
                a, base, off, facing = self._encode(np.asarray(X)[post])
                H, ok = combo_features(boards_tensor([boards[i] for i in post]).to(self.device))
                k = torch.as_tensor([combo_index(hole[i]) for i in post], device=self.device)
                assert bool(ok[torch.arange(len(post)), k].all()), "hole cards collide with the board"
                h = H[torch.arange(len(post)), k]                                      # (m, 14)
                g = self.net.encode_cards(card_numeric(h), combo_classes(self.device)[k])  # (m, W)
                lp = self.net.logp(a, base, g[:, None, :], facing, off)[:, 0]
            out[post] = lp.exp().cpu().numpy()
        return out

    @property
    def has_sizes(self) -> bool:
        return bool(getattr(self.net, "sizes", False))

    def size_probs(self, X: np.ndarray, hole: list[str], boards: list[str | None], base: np.ndarray) -> np.ndarray:
        """n x 15 P(size bucket | hole cards, x) from the size head (sizes=True models), given the size model's
        n x 15 probabilities `base` (models/sizing_v2, impossible buckets zero) as the offset."""
        from poker_player.cards import hand_class
        from poker_player.combos import boards_tensor, combo_index, combo_features
        from poker_player.trajnet import card_numeric, combo_classes

        torch = self.torch
        X = np.asarray(X, np.float32)
        base = np.asarray(base, float)
        valid = torch.as_tensor(base > 0, device=self.device)
        soff = torch.as_tensor(np.log(np.clip(base, 1e-8, 1)), dtype=torch.float32, device=self.device)
        pre = X[:, self.columns.index("street")] == 0
        out = np.zeros((len(hole), base.shape[1]))
        with torch.no_grad():
            num, cat = self.prep(X[:, :len(self.columns)])
            a, _, sbase = self.net.encode_x(torch.from_numpy(num).to(self.device),
                                            torch.from_numpy(cat).to(self.device), with_size=True)
            g = torch.empty(len(hole), a.shape[1], device=self.device)
            ip = np.flatnonzero(pre)
            if len(ip):
                gp = self.net.preflop_card_enc(self.device)
                g[torch.as_tensor(ip, device=self.device)] = gp[torch.as_tensor([hand_class(hole[i]) for i in ip],
                                                                                device=self.device)]
            iq = np.flatnonzero(~pre)
            if len(iq):
                H, ok = combo_features(boards_tensor([boards[i] for i in iq]).to(self.device))
                k = torch.as_tensor([combo_index(hole[i]) for i in iq], device=self.device)
                assert bool(ok[torch.arange(len(iq)), k].all()), "hole cards collide with the board"
                g[torch.as_tensor(iq, device=self.device)] = self.net.encode_cards(
                    card_numeric(H[torch.arange(len(iq)), k]), combo_classes(self.device)[k])
            lp = self.net.size_logp(a, sbase, g[:, None, :], soff, valid)[:, 0]
        out[:] = lp.exp().cpu().numpy()
        return out
