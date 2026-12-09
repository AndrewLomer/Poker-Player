"""Run the build steps in a config (configs/v0.1.yaml) in order: one command rebuilds the data and models.

    python scripts/train.py configs/v0.1.yaml --dry-run           # print the commands
    python scripts/train.py configs/v0.1.yaml                     # run every step whose outputs are missing
    python scripts/train.py configs/v0.1.yaml --only main,sizing  # these steps (also --from / --to)
    python scripts/train.py configs/v0.1.yaml --var models=models_repro --force

A config has `vars` (substituted into {braces}) and `stages`. Each stage runs `python scripts/<script>` with its
`args` (key -> --key value; true -> bare flag; a list -> several values), or copies a folder (`copy: {from, to}`),
and is skipped when all its `outputs` exist (and it did not fail last time), unless --force. A config may `extends: other.yaml` and give `overrides: {stage: {arg: value}}` (null drops
an arg), which is how configs/smoke.yaml shrinks every step. Output of each step goes to
logs/train/<config>/<stage>.log; run.json there records the git commit, commands and times. Stops at the first
failing step.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    if "extends" in cfg:
        base = load(path.parent / cfg["extends"])
        base["vars"] = {**base.get("vars", {}), **cfg.get("vars", {})}
        names = {s["name"] for s in base["stages"]}
        for name, over in (cfg.get("overrides") or {}).items():
            if name not in names:
                sys.exit(f"{path}: override for unknown stage {name!r}")
            for s in base["stages"]:
                if s["name"] == name:
                    s["args"] = {k: v for k, v in {**s.get("args", {}), **over}.items() if v is not None}
        return base
    return cfg


def fill(v, vars_: dict):
    if isinstance(v, str):
        return v.format_map(vars_)
    if isinstance(v, list):
        return [fill(x, vars_) for x in v]
    return v


def command(stage: dict, vars_: dict) -> list[str]:
    cmd = [sys.executable, f"scripts/{stage['script']}"]
    for k, v in (stage.get("args") or {}).items():
        v = fill(v, vars_)
        if v is False:
            continue
        cmd.append(f"--{k}")
        if v is True:
            continue
        cmd += [str(x) for x in v] if isinstance(v, list) else [str(v)]
    return cmd


def select(stages: list[dict], a) -> list[dict]:
    names = [s["name"] for s in stages]
    for n in (a.only.split(",") if a.only else []) + [x for x in (a.from_, a.to) if x]:
        if n not in names:
            sys.exit(f"unknown stage {n!r}; stages: {', '.join(names)}")
    if a.only:
        keep = set(a.only.split(","))
        return [s for s in stages if s["name"] in keep]
    i = names.index(a.from_) if a.from_ else 0
    j = names.index(a.to) + 1 if a.to else len(names)
    return stages[i:j]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--only", help="comma-separated stage names")
    ap.add_argument("--from", dest="from_", help="first stage to run")
    ap.add_argument("--to", help="last stage to run")
    ap.add_argument("--var", action="append", default=[], metavar="NAME=VALUE", help="override a config var")
    ap.add_argument("--force", action="store_true", help="run stages even if their outputs exist")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = ap.parse_args()

    path = Path(a.config)
    cfg = load(path)
    vars_ = dict(cfg.get("vars", {}))
    for kv in a.var:
        k, _, v = kv.partition("=")
        if k not in vars_:
            sys.exit(f"unknown var {k!r}; vars: {', '.join(vars_)}")
        vars_[k] = v
    stages = select(cfg["stages"], a)

    log_dir = ROOT / "logs" / "train" / path.stem
    record = {"config": str(path), "vars": vars_, "commit": git_commit(), "stages": []}
    t_all = time.time()
    for s in stages:
        outs = [ROOT / fill(o, vars_) for o in s.get("outputs", [])]
        failed = log_dir / f"{s['name']}.failed"          # a crash after a model was saved must not count as done
        done = bool(outs) and all(o.exists() for o in outs) and not failed.exists()
        if done and not a.force:
            print(f"[skip] {s['name']}: outputs exist", flush=True)
            continue
        if "copy" in s:
            src, dst = (ROOT / fill(s["copy"][k], vars_) for k in ("from", "to"))
            print(f"[copy] {s['name']}: {src.relative_to(ROOT) if src.is_relative_to(ROOT) else src} -> "
                  f"{dst.relative_to(ROOT) if dst.is_relative_to(ROOT) else dst}", flush=True)
            if not a.dry_run:
                shutil.copytree(src, dst, dirs_exist_ok=True)
                record["stages"].append({"name": s["name"], "copy": [str(src), str(dst)], "rc": 0})
            continue
        cmd = command(s, vars_)
        shown = " ".join(c if " " not in c and "*" not in c else repr(c) for c in cmd[1:])
        if a.dry_run:
            print(f"[run]  {s['name']}: python {shown}", flush=True)
            continue
        log_dir.mkdir(parents=True, exist_ok=True)
        log = log_dir / f"{s['name']}.log"
        print(f"[run]  {s['name']}: python {shown}\n       log: {log}", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            f.write(" ".join(cmd) + "\n\n")
            f.flush()
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        dt = time.time() - t0
        missing = [str(o.relative_to(ROOT)) for o in outs if not o.exists()]
        record["stages"].append({"name": s["name"], "cmd": cmd, "rc": rc, "minutes": round(dt / 60, 1),
                                 "missing_outputs": missing})
        (log_dir / "run.json").write_text(json.dumps(record, indent=2))
        if rc != 0 or missing:
            failed.write_text(f"exit {rc}, missing {missing}\n")
            tail = log.read_text().splitlines()[-15:]
            print("\n".join("       | " + line for line in tail))
            sys.exit(f"[fail] {s['name']}: exit {rc}" + (f", missing {missing}" if missing else ""))
        failed.unlink(missing_ok=True)
        print(f"[done] {s['name']}: {dt / 60:.1f} min", flush=True)
    if not a.dry_run:
        print(f"all done in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
