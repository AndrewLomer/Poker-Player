"""Compare two eval_main.py outputs slice by slice.

    python scripts/compare_eval.py reports/eval/main_10M reports/eval/main_10M_players --out reports/eval/compare.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    A, B = Path(args.a), Path(args.b)
    oa, ob = (json.loads((d / "overall.json").read_text()) for d in (A, B))
    sa, sb = (pd.read_csv(d / "slices.csv", dtype={"value": str}) for d in (A, B))
    assert oa["rows"] == ob["rows"] and (sa["rows"].to_numpy() == sb["rows"].to_numpy()).all(), "different test rows"

    t = sa[["slice", "value", "rows", "logloss_table"]].copy()
    t["ll_A"], t["ll_B"] = sa["logloss_model"], sb["logloss_model"]
    t["ll_change_pct"] = (t["ll_B"] - t["ll_A"]) / t["ll_A"] * 100
    t["acc_A"], t["acc_B"] = sa["acc_model"], sb["acc_model"]
    t["acc_change_pts"] = (t["acc_B"] - t["acc_A"]) * 100
    t.to_csv(Path(args.out).with_suffix(".csv"), index=False)

    def md(df):
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for r in df.itertuples(index=False):
            lines.append("| " + " | ".join(
                f"{v:,}" if isinstance(v, int) else (f"{v:+.2f}" if c.endswith(("_pct", "_pts")) else
                                                     f"{v:.4f}" if isinstance(v, float) else str(v))
                for c, v in zip(cols, r)) + " |")
        return "\n".join(lines)

    focus = t[((t["slice"] == "pot_type") & (t["value"] == "preflop / unraised/limped"))
              | ((t["slice"] == "num_players") & (t["value"] == "2"))
              | ((t["slice"] == "position") & (t["value"] == "BTN/SB"))]
    L = [f"# {A.name} (A) vs {B.name} (B) on the same {oa['rows']:,} test rows", "",
         "`ll_change_pct` < 0 means B has lower (better) log loss.", "",
         "| | log loss A | log loss B | change | acc A | acc B |", "|---|---|---|---|---|---|",
         f"| overall | {oa['logloss_model']:.4f} | {ob['logloss_model']:.4f} | "
         f"{(ob['logloss_model'] - oa['logloss_model']) / oa['logloss_model'] * 100:+.2f}% | "
         f"{oa['acc_model']:.4f} | {ob['acc_model']:.4f} |", "",
         "## Focus slices", "", md(focus), "", "## All slices", "", md(t), ""]
    Path(args.out).write_text("\n".join(L))
    print("\n".join(L[:14]) + "\n" + md(focus))


if __name__ == "__main__":
    main()
