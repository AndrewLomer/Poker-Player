"""scripts/train.py: config loading, overrides and the commands it builds."""

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train", ROOT / "scripts" / "train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


def test_release_config_covers_every_released_model():
    cfg = train.load(ROOT / "configs" / "v0.1.yaml")
    outs = {o.format_map(cfg["vars"]) for s in cfg["stages"] for o in s.get("outputs", [])}
    sys.path.insert(0, str(ROOT / "scripts"))
    from download_models import NEEDED
    for path in NEEDED:
        folder = str(Path(path).parent) if Path(path).parent.name != "models" else path
        assert any(o == path or o.startswith(folder + "/") for o in outs), path


def test_stage_scripts_exist_and_names_are_unique():
    cfg = train.load(ROOT / "configs" / "v0.1.yaml")
    names = [s["name"] for s in cfg["stages"]]
    assert len(names) == len(set(names))
    for s in cfg["stages"]:
        assert ("script" in s) != ("copy" in s), s["name"]
        if "script" in s:
            assert (ROOT / "scripts" / s["script"]).exists(), s["script"]


def test_smoke_overrides_merge_into_the_release_stages():
    base = train.load(ROOT / "configs" / "v0.1.yaml")
    smoke = train.load(ROOT / "configs" / "smoke.yaml")
    assert [s["name"] for s in smoke["stages"]] == [s["name"] for s in base["stages"]]
    assert smoke["vars"]["models"] == "data/smoke/models" and smoke["vars"]["raw"] == base["vars"]["raw"]
    main = next(s for s in smoke["stages"] if s["name"] == "main")
    assert main["args"]["max-rows"] == 200000 and main["args"]["num-leaves"] == 255


def test_command_flags_lists_and_vars():
    stage = {"script": "x.py", "args": {"sites": ["ABS", "PS"], "showdown": True, "mono": 1.0, "skip": False,
                                        "out": "{models}/m"}}
    cmd = train.command(stage, {"models": "M"})
    assert cmd[1:] == ["scripts/x.py", "--sites", "ABS", "PS", "--showdown", "--mono", "1.0", "--out", "M/m"]


def test_dry_run_lists_every_stage():
    r = subprocess.run([sys.executable, "scripts/train.py", "configs/v0.1.yaml", "--dry-run", "--force",
                        "--var", "models=/nonexistent"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    n = len(train.load(ROOT / "configs" / "v0.1.yaml")["stages"])
    assert sum(line.startswith(("[run]", "[copy]")) for line in r.stdout.splitlines()) == n
    assert "--out /nonexistent/traj_v9_sizes" in r.stdout
