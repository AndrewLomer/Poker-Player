"""Fit the showdown-selection correction for the preflop card model, and evaluate it.

    python scripts/fit_selection.py --main models/main --cards models/cards_v2

1. Shown-rate model rho(a, x) = P(cards shown | action, spot): LightGBM on ALL preflop non-fold
   rows (data/processed/cards_v1_all, from build_card_data.py --mode all).
2. Selection model (poker_player.cards.correct_range): a hand c that took action a is shown with
   probability sigmoid(alpha + beta * z(c)), z = standardized equity vs a random hand; alpha is solved
   per row from rho. One beta per (spot type, action), found by grid search on VAL rows as the
   smallest correction for which the implied fold share of every hand is >= 0:
       pi(fold | c, x) = 1 - [pi(call|x) R_call(c|x) + pi(raise|x) R_raise(c|x)] / prior(c)
   (a lower bound on the bias: the data cannot rule out a larger one).
3. Test evaluation: negative fold mass before/after, likelihood on near-unbiased anchor rows
   (calls of an all-in: shown ~94%; short-stack all-in raises: shown iff called), example charts.
Writes models/selection_v1/ and reports/cards/selection.md.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from card_consistency import grid, load_card_model  # noqa: E402
from train_cards import predict  # noqa: E402

from poker_player.cards import CLASS_NAMES, CLASS_PRIOR, correct_range, strength_z  # noqa: E402

SPOTS = ["unopened", "facing 1 raise", "facing 2+ raises", "BB option"]
BETAS = np.round(np.arange(-1.0, 5.01, 0.2), 2)
LAMBDAS = [1e-2, 1e-3, 1e-4, 1e-5]


def spot_of(X, cols) -> np.ndarray:
    facing = X[:, cols.index("facing_bet")] > 0
    r = np.minimum(X[:, cols.index("raises_this_street")], 2).astype(int)
    return np.where(~facing, 3, np.where(r == 0, 0, np.where(r == 1, 1, 2)))


def read_split(root: Path, split: str, k: int, n: int) -> dict:
    d = {"X": np.fromfile(root / f"{split}.X.f32", np.float32).reshape(n, k),
         "act": np.fromfile(root / f"{split}.act.i8", np.int8).astype(np.int64),
         "allin": np.fromfile(root / f"{split}.allin.i8", np.int8)}
    d["cls"] = np.fromfile(root / f"{split}.cls.i16", np.int16).astype(np.int64)
    return d


def shown_features(X, act) -> np.ndarray:
    return np.concatenate([X, act[:, None].astype(np.float32)], 1)


def neg_mass(pi, Rc, Rr, prior) -> torch.Tensor:
    """Per row: sum_c prior(c) * max(0, -fold(c))."""
    fold = 1 - (pi[:, 1:2] * Rc + pi[:, 2:3] * Rr) / prior
    return (torch.clamp(-fold, min=0) * prior).sum(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", default="models/main")
    ap.add_argument("--cards", default="models/cards_v2")
    ap.add_argument("--features", default="data/processed/features_v4")
    ap.add_argument("--shown-data", default="data/processed/cards_v1_all")
    ap.add_argument("--card-data", default="data/processed/cards_v1")
    ap.add_argument("--fit-rows", type=int, default=40_000, help="val rows per spot type for the beta grid")
    ap.add_argument("--eval-rows", type=int, default=300_000)
    ap.add_argument("--tol", type=float, default=0.001, help="allowed negative fold mass when picking beta")
    ap.add_argument("--form", choices=["equity", "class"], default="class",
                    help="equity: g(c) = beta * equity z-score; class: a free offset per hand class")
    ap.add_argument("--steps", type=int, default=300, help="Adam steps per lambda (class form)")
    ap.add_argument("--out", default="models/selection_v2")
    ap.add_argument("--report", default="reports/cards/selection_v2.md")
    args = ap.parse_args()
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # ---------------------------------------------------------------- 1. shown-rate model
    sm = json.loads((Path(args.shown_data) / "meta.json").read_text())
    cols, k = sm["columns"], len(sm["columns"])
    S = {s: read_split(Path(args.shown_data), s, k, sm["rows"][s]) for s in ("train", "val", "test")}
    names = cols + ["act"]
    cat_idx = [names.index(c) for c in sm["categories"]] + [len(cols)]
    ds = {s: (shown_features(S[s]["X"], S[s]["act"]), (S[s]["cls"] >= 0).astype(np.int8)) for s in S}
    params = dict(objective="binary", learning_rate=0.1, num_leaves=127, min_data_in_leaf=200,
                  feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=12, verbose=-1)
    dtr = lgb.Dataset(ds["train"][0], ds["train"][1], feature_name=names, categorical_feature=cat_idx)
    dva = lgb.Dataset(ds["val"][0], ds["val"][1], reference=dtr)
    shown = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
    shown.save_model(str(out / "shown_rate.txt"), num_iteration=shown.best_iteration)
    pt = shown.predict(ds["test"][0])
    yt = ds["test"][1]
    shown_cal = pd.DataFrame({"act": S["test"]["act"], "pred": pt, "actual": yt}).groupby("act").mean()
    shown_ll = float(-np.mean(yt * np.log(pt) + (1 - yt) * np.log(1 - pt)))
    base = yt.mean()
    shown_ll0 = float(-np.mean(yt * np.log(base) + (1 - yt) * np.log(1 - base)))
    print(f"shown-rate model: {shown.best_iteration} rounds, test log loss {shown_ll:.4f} "
          f"(constant {shown_ll0:.4f}) | {time.time() - t0:.0f}s", flush=True)
    del S, ds, dtr, dva

    # ---------------------------------------------------------------- shared pieces
    fm = json.loads((Path(args.features) / "meta.json").read_text())
    assert fm["columns"] == cols
    main = lgb.Booster(model_file=str(Path(args.main) / "model.txt"))
    card, prep, _ = load_card_model(Path(args.cards), dev)
    h = torch.tensor(strength_z(), dtype=torch.float32, device=dev)
    prior = torch.tensor(CLASS_PRIOR, dtype=torch.float32, device=dev)

    def pieces(X):
        """pi (main), shown ranges Q and shown rates rho for call/check and raise, on the GPU."""
        facing = X[:, cols.index("facing_bet")] > 0
        a_call = np.where(facing, 1, 0)
        d = {"X": X, "cls": np.zeros(len(X), np.int64)}
        g = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        return {"pi": g(main.predict(X, num_threads=12)),
                "Qc": g(predict(card, prep, d, dev, act=a_call)), "Qr": g(predict(card, prep, d, dev, act=np.full(len(X), 2))),
                "rc": g(shown.predict(shown_features(X, a_call))), "rr": g(shown.predict(shown_features(X, np.full(len(X), 2))))}

    def preflop_rows(split, n):
        N = fm["rows"][split]
        X = np.fromfile(Path(args.features) / f"{split}.X.f32", np.float32).reshape(N, k)
        idx = np.flatnonzero(X[:, cols.index("street")] == 0)
        return X[np.sort(rng.choice(idx, min(n, len(idx)), replace=False))]

    # ---------------------------------------------------------------- 2. fit the selection per spot type (VAL)
    # Either form ends as per-spot offsets g(c) for call/check and raise: s(c) = sigmoid(alpha + g(c)).
    Xv = preflop_rows("val", 10**9)
    sv = spot_of(Xv, cols)
    G, fitinfo, landscape = {}, {}, []
    for g, name in enumerate(SPOTS):
        idx = np.flatnonzero(sv == g)
        idx = np.sort(rng.choice(idx, min(args.fit_rows, len(idx)), replace=False))
        P = pieces(Xv[idx])
        naive = neg_mass(P["pi"], P["Qc"], P["Qr"], prior).mean().item()
        if args.form == "equity":
            Rc = torch.stack([correct_range(P["Qc"], P["rc"], b, h) for b in BETAS])   # betas x rows x 169
            Rr = torch.stack([correct_range(P["Qr"], P["rr"], b, h) for b in BETAS])
            nm = np.array([[neg_mass(P["pi"], Rc[i], Rr[j], prior).mean().item() for j in range(len(BETAS))]
                           for i in range(len(BETAS))])
            ok = nm <= args.tol
            norm = BETAS[:, None] ** 2 + BETAS[None, :] ** 2
            i, j = np.unravel_index(np.where(ok, norm, np.inf).argmin() if ok.any() else nm.argmin(), nm.shape)
            G[name] = (float(BETAS[i]) * h, float(BETAS[j]) * h)
            fitinfo[name] = {"beta_call": float(BETAS[i]), "beta_raise": float(BETAS[j]), "neg_mass": float(nm[i, j])}
            landscape.append(pd.DataFrame(nm, index=BETAS, columns=BETAS).assign(spot=name))
            del Rc, Rr
        else:
            for lam in LAMBDAS:  # largest penalty (smallest correction) that removes the negative mass
                gc = torch.zeros(169, device=dev, requires_grad=True)
                gr = torch.zeros(169, device=dev, requires_grad=True)
                opt = torch.optim.Adam([gc, gr], lr=0.05)
                for _ in range(args.steps):
                    nm_t = neg_mass(P["pi"], correct_range(P["Qc"], P["rc"], offset=gc),
                                    correct_range(P["Qr"], P["rr"], offset=gr), prior).mean()
                    loss = nm_t + lam * (gc.pow(2).mean() + gr.pow(2).mean())
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    nm_f = neg_mass(P["pi"], correct_range(P["Qc"], P["rc"], offset=gc),
                                    correct_range(P["Qr"], P["rr"], offset=gr), prior).mean().item()
                landscape.append({"spot": name, "lambda": lam, "neg_mass": nm_f,
                                  "rms_offset": float(torch.sqrt((gc ** 2 + gr ** 2).mean() / 2))})
                print(f"    {name} lambda {lam:g}: neg mass {nm_f:.4f}", flush=True)
                if nm_f <= args.tol:
                    break
            G[name] = (gc.detach(), gr.detach())
            fitinfo[name] = {"lambda": lam, "neg_mass": nm_f}
        fitinfo[name].update({"neg_mass_naive": naive, "rows": int(len(idx))})
        print(f"  {name}: neg mass {naive:.4f} -> {fitinfo[name]['neg_mass']:.4f} | {time.time() - t0:.0f}s", flush=True)
        del P
        torch.cuda.empty_cache()
    (pd.concat(landscape) if args.form == "equity" else pd.DataFrame(landscape)).to_csv(out / "fit_landscape.csv")
    torch.save({n: (a.cpu(), b.cpu()) for n, (a, b) in G.items()}, out / "offsets.pt")
    off = pd.DataFrame({f"{n} / {a}": G[n][i].cpu().numpy() for n in SPOTS for i, a in enumerate(["call", "raise"])},
                       index=CLASS_NAMES)
    off.to_csv(out / "offsets.csv")
    (out / "fit.json").write_text(json.dumps({"form": args.form, "fit": fitinfo, "main": args.main,
                                               "cards": args.cards}, indent=2))
    Oc = torch.stack([G[n][0] for n in SPOTS])
    Or = torch.stack([G[n][1] for n in SPOTS])

    def corrected(P, spot):
        si = torch.as_tensor(spot, device=dev, dtype=torch.long)
        return (correct_range(P["Qc"], P["rc"], offset=Oc[si]), correct_range(P["Qr"], P["rr"], offset=Or[si]))

    # ---------------------------------------------------------------- 3a. TEST consistency
    Xt = preflop_rows("test", args.eval_rows)
    st = spot_of(Xt, cols)
    charts = {}
    pos_names = np.array(fm["categories"]["position"] + ["?"], dtype=object)
    pos = pos_names[np.nan_to_num(Xt[:, cols.index("position")], nan=len(pos_names) - 1).astype(int)]
    co = (st == 0) & (pos == "CO") & (Xt[:, cols.index("num_players")] == 6)
    acc = {"naive": [], "corrected": []}
    co_sum = {"naive": np.zeros((3, 169)), "corrected": np.zeros((3, 169))}
    for b in range(0, len(Xt), 50_000):
        sl = slice(b, b + 50_000)
        P = pieces(Xt[sl])
        Rc, Rr = corrected(P, st[sl])
        for kind, (c, r) in {"naive": (P["Qc"], P["Qr"]), "corrected": (Rc, Rr)}.items():
            acc[kind].append(neg_mass(P["pi"], c, r, prior).cpu().numpy())
            call = (P["pi"][:, 1:2] * c / prior).cpu().numpy()
            rai = (P["pi"][:, 2:3] * r / prior).cpu().numpy()
            m = co[sl]
            co_sum[kind] += np.stack([1 - call[m] - rai[m], call[m], rai[m]]).sum(1)
        del P, Rc, Rr
    for kind in acc:
        acc[kind] = np.concatenate(acc[kind])
    cons = pd.DataFrame({"spot": [SPOTS[s] for s in st], "naive": acc["naive"], "corrected": acc["corrected"]})
    cons = cons.groupby("spot").agg(rows=("naive", "size"), neg_mass_naive=("naive", "mean"),
                                    neg_mass_corrected=("corrected", "mean")).reindex(SPOTS)
    overall = (acc["naive"].mean(), acc["corrected"].mean())
    for kind in co_sum:
        charts[kind] = co_sum[kind] / max(co.sum(), 1)

    # ---------------------------------------------------------------- 3b. TEST anchors (near-unbiased shown rows)
    cm = json.loads((Path(args.card_data) / "meta.json").read_text())
    C = read_split(Path(args.card_data), "test", k, cm["rows"]["test"])
    eff = C["X"][:, cols.index("eff_stack_bb")]
    anchors = {
        "call of an all-in (shown ~94%)": (C["act"] == 1) & (C["X"][:, cols.index("call_is_allin")] == 1),
        "all-in raise, eff stack <= 15bb": (C["act"] == 2) & (C["allin"] == 1) & (eff <= 15),
        "all-in raise, eff stack 15-30bb": (C["act"] == 2) & (C["allin"] == 1) & (eff > 15) & (eff <= 30),
        "(biased) call, not all-in": (C["act"] == 1) & (C["X"][:, cols.index("call_is_allin")] == 0),
        "(biased) raise, not all-in": (C["act"] == 2) & (C["allin"] == 0),
    }
    a_rows = []
    for name, m in anchors.items():
        X, a, cls = C["X"][m], C["act"][m], C["cls"][m]
        if len(X) == 0:
            continue
        P = pieces(X)
        Rc, Rr = corrected(P, spot_of(X, cols))
        is_r = torch.tensor(a == 2, device=dev)[:, None]
        Q = torch.where(is_r, P["Qr"], P["Qc"])
        R = torch.where(is_r, Rr, Rc)
        ci = torch.tensor(cls, device=dev)
        nll = lambda M, ci=ci: float(-torch.log(M.gather(1, ci[:, None]).clamp_min(1e-12)).mean())  # noqa: E731
        zbar = lambda M: float((M * h).sum(1).mean())  # noqa: E731
        a_rows.append({"rows": name, "n": int(m.sum()), "nll_naive": nll(Q), "nll_corrected": nll(R),
                       "mean_strength_actual": float(h[ci].mean()), "mean_strength_naive": zbar(Q),
                       "mean_strength_corrected": zbar(R)})
    anc = pd.DataFrame(a_rows)

    # short-stack raises: how many are all-in (does the all-in range stand for the raise range?)
    A = read_split(Path(args.shown_data), "test", k, sm["rows"]["test"])
    effA = A["X"][:, cols.index("eff_stack_bb")]
    share = {lab: float(A["allin"][(A["act"] == 2) & m].mean()) for lab, m in
             {"<=15bb": effA <= 15, "15-30bb": (effA > 15) & (effA <= 30), "30bb+": effA > 30}.items()}

    # ---------------------------------------------------------------- report
    bt = pd.DataFrame(fitinfo).T
    L = ["# Preflop showdown-selection correction", "",
         f"Main `{args.main}`, card model `{args.cards}`; selection s(c) = sigmoid(alpha + g(c)), "
         + ("g = beta * standardized equity vs a random hand" if args.form == "equity" else
            "g = a free offset per hand class (per spot type and action)")
         + ", alpha solved per row from the shown rate.", "",
         f"**Shown-rate model:** test log loss {shown_ll:.4f} vs {shown_ll0:.4f} for a constant; "
         "mean predicted vs actual by action (0 check, 1 call, 2 raise):", "", shown_cal.round(4).to_string(), "",
         f"## Fit per spot type ({args.form} form, val rows; smallest correction with neg. fold mass <= "
         f"{args.tol})", "", bt.to_string(), "",
         "## Test: negative fold mass (share of dealt hands the implied fold share is short by)", "",
         f"Overall: naive {overall[0] * 100:.2f}% -> corrected {overall[1] * 100:.2f}%", "", cons.round(4).to_string(), "",
         "## Test: near-unbiased anchor rows", "",
         "NLL = mean -log P(actual class); strength = mean z of the hand (actual vs range mean). "
         "Anchors are near-unbiased, so the corrected range should fit them at least as well; the "
         "(biased) rows are ordinary shown rows, which the correction is MEANT to fit worse.", "",
         anc.round(4).to_string(index=False), "",
         "Share of raises that are all-in (all test rows, shown or not): "
         + ", ".join(f"{k} {v * 100:.0f}%" for k, v in share.items()), ""]
    for kind in ("naive", "corrected"):
        L += [f"## Unopened CO, 6 players dealt, {kind}: implied RAISE % per hand", "", grid(charts[kind][2]), "",
              f"## ... {kind}: implied FOLD % per hand", "", grid(charts[kind][0]), ""]
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(L))
    (out / "metrics.json").write_text(json.dumps({
        "shown_rate_test_logloss": shown_ll, "shown_rate_constant_logloss": shown_ll0,
        "neg_mass_test": {"naive": float(overall[0]), "corrected": float(overall[1])},
        "by_spot": cons.reset_index().to_dict("records"), "anchors": a_rows, "allin_share_of_raises": share,
        "seconds": round(time.time() - t0)}, indent=2, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
