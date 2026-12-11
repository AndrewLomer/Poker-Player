"""Preflop card-conditional policy pi(action | hand class, spot), fitted by maximum likelihood with
the cards as a hidden variable and an explicit model of which hands get shown.

    python scripts/train_policy.py --out models/policy_v1

Data: data/processed/cards_v1_preflop (build_card_data.py --mode preflop): EVERY preflop decision,
folds included, with the hand class when it was shown (cls -1 = hidden).

Model (one network, input = the features_v4 columns of the spot x):
    pi(a | c, x)      softmax over fold / call-check / raise, for all 169 classes at once
    s_a(c, x)         P(cards shown | action a, class c, x) = sigmoid(alpha_a(x) + g[spot, a, c])
                      alpha from the same network, g a free per-class offset (L2 penalty); s_fold = 0
Likelihood of a row with action a:
    shown, class c:   prior(c) * pi(a | c, x) * s_a(c, x)
    hidden:           sum_c prior(c) * pi(a | c, x) * (1 - s_a(c, x))
Folds are never negative by construction; hidden calls/raises are evidence too.

Evaluation (test): action log loss of the implied marginal vs the main model, shown-rate calibration,
shown-hand likelihood vs the card model (--cards), near-unbiased all-in anchors (true range prior * pi vs card
model v1's shown range), example charts. Writes models/<out>/ and reports/cards/<out name>.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from card_consistency import grid, load_card_model  # noqa: E402
from poker_player.cards import CLASS_NAMES, CLASS_PRIOR, N_CLASSES, NAME_TO_CLASS, strength_z  # noqa: E402
from train_cards import Prep, predict  # noqa: E402
from poker_player.nets import SPOTS, PolicyNet, spot_of  # noqa: E402,F401

PREMIUM = ["AA", "KK", "QQ", "JJ", "AKs", "AKo"]


def nll(logpi, logit_s, y, cls, log_prior, w=None):
    """Mean (weighted) negative log-likelihood of (action, shown class or hidden) per row."""
    B = y.shape[0]
    lp_a = logpi.gather(2, y.view(B, 1, 1).expand(B, N_CLASSES, 1)).squeeze(2)          # B x 169
    j = (y - 1).clamp(min=0).view(B, 1, 1).expand(B, 1, N_CLASSES)
    l_s = F.logsigmoid(logit_s).gather(1, j).squeeze(1)
    l_ns = F.logsigmoid(-logit_s).gather(1, j).squeeze(1)
    l_ns = torch.where((y == 0)[:, None], torch.zeros_like(l_ns), l_ns)                  # folds never shown
    hidden = torch.logsumexp(log_prior + lp_a + l_ns, dim=1)
    c = cls.clamp(min=0)[:, None]
    shown = (log_prior[c] + lp_a.gather(1, c) + l_s.gather(1, c)).squeeze(1)
    ll = torch.where(cls >= 0, shown, hidden)
    return -ll.mean() if w is None else -(w * ll).sum() / w.sum()


FIRST_ONLY = {"on": False, "col": None}


class MonotoneFold:
    """Soft prior: a hand should not fold more often than a clearly weaker hand in the same spot.
    For each class c, compare its fold probability with the LOWEST fold probability among classes at least
    `margin` sd weaker (equity vs a random hand, strength_z); penalty = mean over rows and classes of
    relu(fold(c) - that minimum). Shown rows only pin down pi * s, so this decides what the data cannot
    (e.g. AA "folding" 13% unopened). The margin leaves room for human choices like suited connectors over
    weak offsuit hands or polarized 4-bet bluffs. The weaker side is detached: otherwise the cheapest fix is
    to make weak suited hands fold more (54s went 31% -> 85% unopened in policy_v6_mono1)."""

    def __init__(self, margin: float, dev):
        z = strength_z()
        order = np.argsort(z, kind="stable")
        zs = z[order]
        j = np.searchsorted(zs, zs - margin, side="left") - 1   # last sorted index with z < z_i - margin
        keep = j >= 0
        self.order = torch.tensor(order, device=dev)
        self.i = torch.tensor(np.flatnonzero(keep), device=dev)
        self.j = torch.tensor(j[keep], device=dev)

    def __call__(self, logpi: torch.Tensor) -> torch.Tensor:
        fold = logpi[:, :, 0].exp()[:, self.order]                        # B x 169, weakest first
        cm = torch.cummin(fold, dim=1).values.detach()  # reference only: never push a weaker hand to fold MORE
        return F.relu(fold[:, self.i] - cm[:, self.j]).mean()


def _raw(root: Path, split: str, k: int, n: int) -> tuple[dict, np.ndarray]:
    """Memory-mapped arrays of one split and the mask of rows to use (--first-only: a player's first preflop
    decision, the only place where the prior is the dealing odds)."""
    d = {"X": np.memmap(root / f"{split}.X.f32", np.float32, mode="r", shape=(n, k)),
         "y": np.fromfile(root / f"{split}.y.i8", np.int8),
         "cls": np.fromfile(root / f"{split}.cls.i16", np.int16),
         "act": np.fromfile(root / f"{split}.act.i8", np.int8),
         "allin": np.fromfile(root / f"{split}.allin.i8", np.int8)}
    m = d["X"][:, FIRST_ONLY["col"]] == 0 if FIRST_ONLY["on"] else np.ones(n, bool)
    return d, m


def gather(parts: list[tuple[dict, np.ndarray]], chunk=1_000_000) -> dict:
    """Concatenate the masked rows of several splits into fresh arrays, copying X in chunks, so RAM holds only the
    result (reading whole files and concatenating peaked at ~19 GB RSS and was killed at 23 GB)."""
    sizes = [int(m.sum()) for _, m in parts]
    k = parts[0][0]["X"].shape[1]
    out = {"X": np.empty((sum(sizes), k), np.float32)}
    at = 0
    for (d, m), size in zip(parts, sizes):
        for i in range(0, len(m), chunk):
            mm = m[i:i + chunk]
            c = int(mm.sum())
            out["X"][at:at + c] = d["X"][i:i + chunk][mm]
            at += c
    for kk, dt in (("y", np.int64), ("cls", np.int64), ("act", np.int64), ("allin", np.int8)):
        out[kk] = np.concatenate([d[kk][m] for d, m in parts]).astype(dt)
    return out


def load(root: Path, split: str, k: int, n: int) -> dict:
    return gather([_raw(root, split, k, n)])


def to_gpu(d: dict, prep: Prep, cols, dev, chunk=2_000_000) -> dict:
    nums, cats = [], []
    for i in range(0, len(d["y"]), chunk):
        num, cat = prep(d["X"][i:i + chunk])
        nums.append(torch.from_numpy(num).to(dev, torch.float16))
        cats.append(torch.from_numpy(cat).to(dev, torch.int16))
    w = d.get("w", np.ones(len(d["y"]), np.float32))
    return {"num": torch.cat(nums), "cat": torch.cat(cats),
            "spot": torch.from_numpy(spot_of(d["X"], cols).astype(np.int8)).to(dev),
            "y": torch.from_numpy(d["y"].astype(np.int8)).to(dev), "cls": torch.from_numpy(d["cls"].astype(np.int16)).to(dev),
            "w": torch.from_numpy(w.astype(np.float32)).to(dev)}


@torch.no_grad()
def run(model, T: dict, bs=32768):
    """-> pi (n x 169 x 3) and s (n x 2 x 169) as float32 tensors on the GPU (keep n moderate)."""
    model.eval()
    P, S = [], []
    for i in range(0, T["y"].shape[0], bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp, ls = model(T["num"][i:i + bs].float(), T["cat"][i:i + bs].long(), T["spot"][i:i + bs].long())
        P.append(lp.exp())
        S.append(torch.sigmoid(ls))
    return torch.cat(P), torch.cat(S)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/cards_v2_preflop")
    ap.add_argument("--card-data", default="data/processed/cards_v2", help="for the all-in anchors")
    ap.add_argument("--features", default="data/processed/features_v4", help="for the example charts")
    ap.add_argument("--main", default="models/main")
    ap.add_argument("--cards", default="models/cards_v2")
    ap.add_argument("--out", default="models/policy_v1")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--g-penalty", type=float, default=1e-3, help="L2 on the per-class selection offsets")
    ap.add_argument("--g-form", choices=["free", "strength", "both"], default="free",
                    help="per-class selection offset: free per class, slope x hand strength, or both")
    ap.add_argument("--mono-penalty", type=float, default=0.0,
                    help="weight of the monotone-fold prior (0 = off; see MonotoneFold)")
    ap.add_argument("--mono-margin", type=float, default=1.5, help="strength gap (sd) for 'clearly weaker'")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shown-data", default="",
                    help="e.g. data/processed/cards_v1: take ALL shown rows from here and only the hidden rows "
                         "of --data, weighted up (more card data, same likelihood)")
    ap.add_argument("--first-only", action="store_true",
                    help="only each player's first preflop decision of the hand (prior = dealing odds holds)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    t0 = time.time()
    dev = "cuda"
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / "meta.json").read_text())
    cols, cats, k = meta["columns"], meta["categories"], len(meta["columns"])
    FIRST_ONLY.update(on=args.first_only, col=cols.index("hero_acted_this_street"))

    # ---------------------------------------------------------------- data
    def assemble(split):
        """All rows of --data, or (with --shown-data) every shown row of the full card data plus the
        hidden rows of --data weighted by (all files / files in --data): an unbiased estimate of the
        full likelihood, since --data is a random sample of files."""
        if not args.shown_data:
            return load(root, split, k, meta["rows"][split])
        sm = json.loads((Path(args.shown_data) / "meta.json").read_text())
        sd, sm_mask = _raw(Path(args.shown_data), split, k, sm["rows"][split])
        d, m = _raw(root, split, k, meta["rows"][split])
        hid = m & (d["cls"] < 0)
        out = gather([(sd, sm_mask), (d, hid)])
        out["w"] = np.concatenate([np.ones(int(sm_mask.sum()), np.float32),
                                   np.full(int(hid.sum()), sm["files"] / meta["files"], np.float32)])
        return out

    tr = assemble("train")
    if args.max_rows:
        tr = {kk: v[: args.max_rows] for kk, v in tr.items()}
    prep = Prep(tr["X"][np.random.default_rng(0).choice(len(tr["y"]), min(2_000_000, len(tr["y"])), replace=False)],
                cols, cats)
    T = to_gpu(tr, prep, cols, dev)
    n = T["y"].shape[0]
    print(f"train rows: {n:,}, of which shown {(tr['cls'] >= 0).sum():,}; hidden weight "
          f"{tr.get('w', np.ones(1)).max():.3f}", flush=True)
    del tr
    va = assemble("val")
    V = to_gpu(va, prep, cols, dev)
    print(f"train {n:,} rows on GPU ({torch.cuda.memory_allocated() / 1e9:.1f} GB) | {time.time() - t0:.0f}s", flush=True)

    log_prior = torch.tensor(np.log(CLASS_PRIOR), dtype=torch.float32, device=dev)
    model = PolicyNet(T["num"].shape[1], prep.cat_sizes, args.hidden, args.layers, g_form=args.g_form).to(dev)
    opt = torch.optim.AdamW([p for nm, p in model.named_parameters() if nm not in ("g", "beta")],
                            lr=args.lr, weight_decay=1e-4)
    opt.add_param_group({"params": [p for p in (model.g, model.beta) if p.requires_grad], "weight_decay": 0.0})
    mono = MonotoneFold(args.mono_margin, dev)
    steps = args.epochs * (n // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    def val_loss():
        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in range(0, V["y"].shape[0], 32768):
                sl = slice(i, i + 32768)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lp, ls = model(V["num"][sl].float(), V["cat"][sl].long(), V["spot"][sl].long())
                tot += nll(lp, ls.float(), V["y"][sl].long(), V["cls"][sl].long(), log_prior,
                           V["w"][sl]).item() * V["w"][sl].sum().item()
        return tot / V["w"].sum().item()

    # ---------------------------------------------------------------- train
    best, history = np.inf, []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for b in range(n // args.batch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp, ls = model(T["num"][idx].float(), T["cat"][idx].long(), T["spot"][idx].long())
            loss = (nll(lp, ls.float(), T["y"][idx].long(), T["cls"][idx].long(), log_prior, T["w"][idx])
                    + args.g_penalty * model.g.pow(2).mean())
            if args.mono_penalty:
                loss = loss + args.mono_penalty * mono(lp.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        v = val_loss()
        history.append({"epoch": ep + 1, "train": tot / (n // args.batch), "val_nll": v})
        print(f"  epoch {ep + 1}: train {history[-1]['train']:.4f} val {v:.4f} | {time.time() - t0:.0f}s", flush=True)
        if v < best:
            best = v
            torch.save(model.state_dict(), out / "model.pt")
    model.load_state_dict(torch.load(out / "model.pt"))
    del T, V
    torch.cuda.empty_cache()
    (out / "meta.json").write_text(json.dumps({"columns": cols, "categories": cats, "args": vars(args),
                                               "prep": prep.state(), "n_num": len(prep.num_idx) + len(prep.miss_idx),
                                               "spots": SPOTS, "history": history}, indent=2))

    # ---------------------------------------------------------------- evaluation
    prior = torch.tensor(CLASS_PRIOR, dtype=torch.float32, device=dev)
    h = torch.tensor(strength_z(), dtype=torch.float32, device=dev)
    main = lgb.Booster(model_file=str(Path(args.main) / "model.txt"))
    card, cprep, _ = load_card_model(Path(args.cards), dev)
    te = load(root, "test", k, meta["rows"]["test"])
    rows, shown_cal, shown_cls = [], [], []
    pm_all = main.predict(te["X"], num_threads=12)
    scope = "first preflop decisions only" if args.first_only else "all preflop decisions"
    for i in range(0, len(te["y"]), 100_000):
        sl = slice(i, i + 100_000)
        d = {kk: v[sl] for kk, v in te.items()}
        Pi, S = run(model, to_gpu(d, prep, cols, dev))
        marg = (prior[None, :, None] * Pi).sum(1)                                   # n x 3
        y = torch.from_numpy(d["y"]).to(dev)
        cls = torch.from_numpy(d["cls"]).to(dev)
        rows.append(pd.DataFrame({"spot": spot_of(d["X"], cols), "y": d["y"],
                                  "ll_policy": torch.log(marg.gather(1, y[:, None]).squeeze(1)).cpu().numpy(),
                                  "ll_main": np.log(pm_all[sl][np.arange(len(d["y"])), d["y"]])}))
        # shown rate per action: sum_c P(c | a, x) s_a(c, x)
        for a in (1, 2):
            m = y == a
            pc = prior * Pi[m][:, :, a]
            pc = pc / pc.sum(1, keepdim=True)
            shown_cal.append(pd.DataFrame({"action": a, "pred": (pc * S[m][:, a - 1]).sum(1).cpu().numpy(),
                                           "actual": (cls[m] >= 0).cpu().numpy()}))
        # shown-hand likelihood: P(c | a, x, shown) prop. to prior * pi * s, vs the card model (--cards)
        m = (cls >= 0) & (y > 0)
        if m.any():
            ym, cm = y[m], cls[m]
            pis = Pi[m].gather(2, ym.view(-1, 1, 1).expand(-1, N_CLASSES, 1)).squeeze(2)
            ss = S[m].gather(1, (ym - 1).view(-1, 1, 1).expand(-1, 1, N_CLASSES)).squeeze(1)
            q = prior * pis * ss
            q = q / q.sum(1, keepdim=True)
            mn = m.cpu().numpy()
            dq = {"X": d["X"][mn], "cls": d["cls"][mn]}
            act = np.where(d["y"][mn] == 2, 2, np.where(d["X"][mn][:, cols.index("facing_bet")] > 0, 1, 0))
            Q1 = torch.tensor(predict(card, cprep, dq, dev, act=act), device=dev)
            shown_cls.append(pd.DataFrame({
                "y": d["y"][mn], "nll_policy": -torch.log(q.gather(1, cm[:, None]).squeeze(1)).cpu().numpy(),
                "nll_cards": -torch.log(Q1.gather(1, cm[:, None]).squeeze(1).clamp_min(1e-12)).cpu().numpy()}))
    R = pd.concat(rows)
    act_tab = R.groupby("spot").agg(rows=("y", "size"), nll_policy=("ll_policy", lambda v: -v.mean()),
                                    nll_main=("ll_main", lambda v: -v.mean()))
    act_tab.index = [SPOTS[i] for i in act_tab.index]
    act_overall = (-R["ll_policy"].mean(), -R["ll_main"].mean())
    sc = pd.concat(shown_cal).groupby("action")[["pred", "actual"]].mean()
    sh = pd.concat(shown_cls).groupby("y")[["nll_policy", "nll_cards"]].mean()
    sh.index = ["call/check", "raise"][: len(sh)]

    # anchors: near-unbiased shown rows -> true range prior * pi(a|c,x) vs card v1's shown range
    cm_ = json.loads((Path(args.card_data) / "meta.json").read_text())
    C = load(Path(args.card_data), "test", k, cm_["rows"]["test"])
    eff = C["X"][:, cols.index("eff_stack_bb")]
    anchors = {
        "call of an all-in (shown ~94%)": (C["act"] == 1) & (C["X"][:, cols.index("call_is_allin")] == 1),
        "all-in raise, eff stack <= 15bb": (C["act"] == 2) & (C["allin"] == 1) & (eff <= 15),
        "all-in raise, eff stack 15-30bb": (C["act"] == 2) & (C["allin"] == 1) & (eff > 15) & (eff <= 30),
    }
    arows = []
    for name, m in anchors.items():
        if not m.any():                                  # possible on small data (configs/smoke.yaml)
            continue
        d = {kk: v[m] for kk, v in C.items()}
        Pi, _ = run(model, to_gpu(d, prep, cols, dev))
        a = torch.from_numpy(np.where(d["act"] == 2, 2, 1)).to(dev)
        r = prior * Pi.gather(2, a.view(-1, 1, 1).expand(-1, N_CLASSES, 1)).squeeze(2)
        r = r / r.sum(1, keepdim=True)
        Q1 = torch.tensor(predict(card, cprep, d, dev), device=dev)
        ci = torch.from_numpy(d["cls"]).to(dev)[:, None]
        arows.append({"rows": name, "n": int(m.sum()),
                      "nll_policy_true_range": float(-torch.log(r.gather(1, ci)).mean()),
                      "nll_cards_shown_range": float(-torch.log(Q1.gather(1, ci).clamp_min(1e-12)).mean()),
                      "strength_actual": float(h[ci].mean()), "strength_policy": float((r * h).sum(1).mean()),
                      "strength_cards": float((Q1 * h).sum(1).mean())})
    anc = pd.DataFrame(arows)

    # example charts from random preflop test rows of features_v3
    fm = json.loads((Path(args.features) / "meta.json").read_text())
    Xf = np.fromfile(Path(args.features) / "test.X.f32", np.float32).reshape(fm["rows"]["test"], k)
    Xf = Xf[(Xf[:, cols.index("street")] == 0) & (Xf[:, cols.index("hero_acted_this_street")] == 0)]
    sp = spot_of(Xf, cols)
    pos_names = np.array(cats["position"] + ["?"], dtype=object)
    pos = pos_names[np.nan_to_num(Xf[:, cols.index("position")], nan=len(pos_names) - 1).astype(int)]
    six = Xf[:, cols.index("num_players")] == 6
    charts = {}
    for label, m in {"Unopened CO, 6 players dealt": (sp == 0) & (pos == "CO") & six,
                     "BB facing one raise, 6 players dealt": (sp == 1) & (pos == "BB") & six}.items():
        if not m.any():
            continue
        d = {"X": Xf[m][:20000], "y": np.zeros(min(m.sum(), 20000), np.int64), "cls": np.zeros(min(m.sum(), 20000), np.int64)}
        Pi, _ = run(model, to_gpu(d, prep, cols, dev))
        charts[label] = (int(len(d["y"])), Pi.mean(0).cpu().numpy())     # 169 x 3
    g = model.offsets().detach().cpu().numpy()
    offs = pd.DataFrame({f"{SPOTS[s]} / {a}": g[s, j] for s in range(len(SPOTS)) for j, a in enumerate(["call", "raise"])},
                        index=CLASS_NAMES)
    offs.to_csv(out / "selection_offsets.csv")

    metrics = {"val_nll": best, "test_action_nll": {"policy_marginal": act_overall[0], "main": act_overall[1]},
               "shown_rate": sc.to_dict(), "shown_class_nll": sh.to_dict(), "anchors": arows, "history": history,
               "seconds": round(time.time() - t0)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    L = [f"# Preflop card-conditional policy `{out}`", "",
         f"Max likelihood over {scope}, hidden cards and a shown-hand selection model "
         "(see scripts/train_policy.py). Anchors and charts use the same scope.", "",
         f"## Action log loss on test ({len(R):,} preflop rows): implied marginal vs main model", "",
         f"Overall: policy {act_overall[0]:.4f} vs main {act_overall[1]:.4f}", "", act_tab.round(4).to_string(), "",
         "## Shown rate per action, predicted vs actual (test)", "", sc.round(4).to_string(), "",
         "## Shown hands: -log P(class | action, spot, shown), policy vs the card model (--cards)", "", sh.round(4).to_string(), "",
         "## Near-unbiased anchors: true range from the policy vs the card model (--cards)'s shown range", "",
         anc.round(4).to_string(index=False), ""]
    L += ["## Implied FOLD % of premium hands in the chart spots (real players almost never fold these)", ""]
    for label, (nrows, P) in charts.items():
        L.append(f"- {label}: " + ", ".join(f"{h} {P[NAME_TO_CLASS[h], 0] * 100:.1f}" for h in PREMIUM))
    L.append("")
    for label, (nrows, P) in charts.items():
        for j, an in [(2, "RAISE"), (1, "CALL"), (0, "FOLD")]:
            L += [f"## {label} ({nrows:,} rows): {an} % per hand", "", grid(P[:, j]), ""]
    L += ["## Largest selection offsets (hands shown more than average after this action)", ""]
    for c in offs.columns:
        top = offs[c].sort_values(ascending=False)
        L.append(f"- {c}: top " + ", ".join(f"{i} {v:+.2f}" for i, v in top.head(6).items())
                 + " | bottom " + ", ".join(f"{i} {v:+.2f}" for i, v in top.tail(4).items()))
    report = ROOT / "reports" / "cards" / f"{out.name}.md"
    report.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
