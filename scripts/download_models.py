"""Download the trained models the inference API needs from the GitHub release and unpack them into models/.

    python scripts/download_models.py            # skips if the models are already there
    python scripts/download_models.py --force    # re-download

The archive (built with `tar -czf dist/poker-player-models-v2.tar.gz models/...`) holds only what
poker_player.predict.Predictor and the tests use; experiment models are not published.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "models-v2"
NAME = "poker-player-models-v2.tar.gz"
URL = f"https://github.com/AndrewLomer/Poker-Player/releases/download/{TAG}/{NAME}"
SHA256 = "8629b6c27a4c2157ca96864c8cf6e2c6fedc0d3c38e354b89da08ac7fef8a931"
NEEDED = ["models/main/model.txt", "models/policy_v4/model.pt", "models/sizing_v2/model.txt",
          "models/sizing_cards_v1/cards.txt", "models/sizing_cards_post_v1/cards.txt",
          "models/traj_v7_river/model.pt", "models/population_v1.json"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="download even if the models are present")
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()
    if not a.force and all((ROOT / p).exists() for p in NEEDED):
        print("models already present (use --force to re-download)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / NAME
        print(f"downloading {a.url}")
        h = hashlib.sha256()
        with urllib.request.urlopen(a.url) as r, open(dst, "wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != SHA256:
            sys.exit(f"checksum mismatch: got {h.hexdigest()}, expected {SHA256}")
        with tarfile.open(dst) as t:
            names = t.getnames()
            if any(not n.startswith("models/") for n in names):
                sys.exit("unexpected paths in the archive")
            t.extractall(ROOT, filter="data")
    missing = [p for p in NEEDED if not (ROOT / p).exists()]
    if missing:
        sys.exit(f"still missing after extraction: {missing}")
    print(f"unpacked {len(names)} entries into {ROOT / 'models'}")


if __name__ == "__main__":
    main()
