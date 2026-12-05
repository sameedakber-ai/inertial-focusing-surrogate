"""Fetch and verify the third-party inputs. Nothing fetched here is committed.

1. Su et al. (2021) ESI archive (DNS lift databases), doi:10.1039/D1LC00225B.
   The publisher's site serves it to browsers but answers scripted requests
   with HTTP 403 (a bot check). The script tries a plain download once; if
   that fails it prints where to save the file from a browser. Either way the
   SHA-256 checksum is verified before extraction.
2. The MF-lift repository of Ward-Bond et al. at a pinned commit (GPL-3.0),
   used only to evaluate the authors' released checkpoints for comparison.

Usage: uv run python scripts/download_data.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_su(cfg: dict) -> None:
    d = cfg["data"]
    zpath = REPO / d["raw_zip"]
    zpath.parent.mkdir(parents=True, exist_ok=True)
    if not zpath.exists():
        print(f"downloading {d['raw_zip_url']}")
        try:
            urllib.request.urlretrieve(d["raw_zip_url"], zpath)
        except Exception as exc:  # the publisher blocks non-browser clients
            zpath.unlink(missing_ok=True)
            sys.exit(
                f"Automatic download failed ({exc}).\n"
                f"Open {d['raw_zip_url']} in a browser (free, no login) and save the zip as\n"
                f"  {zpath}\nthen run this script again."
            )
    got = sha256(zpath)
    if got != d["raw_zip_sha256"]:
        sys.exit(f"checksum mismatch for {zpath}: {got} != {d['raw_zip_sha256']}")
    out = zpath.parent / "su2021"
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if m.endswith(".data"):
                target = (out / m).resolve()
                if out.resolve() not in target.parents:
                    sys.exit(f"unsafe path in archive: {m}")
                z.extract(m, out)
    print(f"ok: Su et al. databases in {out}")


def fetch_mflift(cfg: dict) -> None:
    d = cfg["data"]
    dest = REPO / d["mfl_dir"]
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", d["mfl_repo"], str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", str(d["mfl_commit"])], check=True)
    print(f"ok: MF-lift checkpoints in {dest}/checkpoints (GPL-3.0, not committed)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    fetch_su(cfg)
    fetch_mflift(cfg)


if __name__ == "__main__":
    main()
