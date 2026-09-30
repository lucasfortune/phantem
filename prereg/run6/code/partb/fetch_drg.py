"""Part B for CZ-DRG-1 [36185] / CZ-DRG-2 [36176], step 1: download frames, mdoc, deposited tomogram.

    python fetch_drg.py 36185 [36176] [--dest raw]

Per run into raw/<run>/: frames/ (35 gain-corrected MRC stacks, 5 fractions each, ~5.9 GB; no gain
reference needed), the mdoc (placed next to the frames for AreTomo3's mdoc mode), and the deposited
tomogram (IMOD WBP, CTF-corrected, 20.579 A, 1024 x 1024 x 250) for the registration gates.
Resumable: complete files are skipped by size; partial files are continued.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = json.load(open(HERE / "drg_artifacts.json"))


def fetch(url, dest, size=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        print(f"  ok  {dest.name}"); return
    tmp = dest.with_suffix(dest.suffix + ".part")
    pos = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url)
    if pos:
        req.add_header("Range", f"bytes={pos}-")
    with urllib.request.urlopen(req) as r, open(tmp, "ab" if pos else "wb") as f:
        total = pos + int(r.headers.get("Content-Length", 0))
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk); pos += len(chunk)
            sys.stdout.write(f"\r  {dest.name}: {pos / 1e9:.2f}/{total / 1e9:.2f} GB"); sys.stdout.flush()
    print()
    if size is not None and tmp.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: {tmp.stat().st_size} bytes, expected {size}")
    tmp.rename(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", choices=list(ART))
    ap.add_argument("--dest", default=str(HERE / "raw"))
    a = ap.parse_args()
    for run in a.runs:
        A, d = ART[run], Path(a.dest) / run
        for fr in A["frames"]:
            fetch(fr["url"], d / "frames" / fr["url"].rsplit("/", 1)[1], fr["size"])
        fetch(A["mdoc"], d / "frames" / A["mdoc"].rsplit("/", 1)[1])
        fetch(A["rawtlt"], d / A["rawtlt"].rsplit("/", 1)[1])
        fetch(A["deposited_tomogram"]["url"], d / "deposited_tomogram.mrc", A["deposited_tomogram"]["size"])
        print(run, "complete in", d)
