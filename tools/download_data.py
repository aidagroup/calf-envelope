#!/usr/bin/env python3
"""Download the data of the paper (checkpoints and raw results) from Yandex Disk.

The files are listed in DATA_FILES.tsv (md5, size in bytes, path relative to the
repository root).  They are fetched from the public folder DATA_URL and placed at
these paths; files that are already present with the right md5 are skipped, so the
script can be interrupted and restarted.

    python tools/download_data.py                 # everything (about 23 GB)
    python tools/download_data.py data/results    # only the raw results (0.5 GB)
    python tools/download_data.py --list

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "DATA_FILES.tsv"
# Public link of the Yandex Disk folder; may be overridden by the environment variable CALF_DATA_URL.
DATA_URL = "https://disk.yandex.ru/d/2muiaRRF1syETA"
API = "https://cloud-api.yandex.net/v1/disk/public/resources/download"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest() -> list[tuple[str, int, str]]:
    rows = []
    for line in MANIFEST.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, size, rel = line.split("\t")
            rows.append((digest, int(size), rel))
    return rows


def fetch(url: str, digest: str, size: int, rel: str, retries: int = 5) -> str:
    dst = ROOT / rel
    if dst.is_file() and dst.stat().st_size == size and md5(dst) == digest:
        return "ok"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    query = urllib.parse.urlencode({"public_key": url, "path": "/" + rel})
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=60) as r:
                href = json.load(r)["href"]
            with urllib.request.urlopen(href, timeout=120) as r, open(tmp, "wb") as f:
                for chunk in iter(lambda: r.read(1 << 20), b""):
                    f.write(chunk)
            if md5(tmp) != digest:
                raise IOError("md5 mismatch")
            os.replace(tmp, dst)
            return "downloaded"
        except (urllib.error.URLError, IOError, KeyError, TimeoutError) as e:
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{rel}: {last}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", nargs="*", help="download only the paths that start with one of these prefixes")
    ap.add_argument("--url", default=os.environ.get("CALF_DATA_URL", DATA_URL), help="public link of the folder")
    ap.add_argument("--jobs", type=int, default=4, help="parallel downloads")
    ap.add_argument("--list", action="store_true", help="print the selected files and exit")
    args = ap.parse_args()

    rows = [r for r in read_manifest() if not args.prefix or any(r[2].startswith(p) for p in args.prefix)]
    total = sum(r[1] for r in rows)
    print(f"{len(rows)} files, {total / 2**30:.2f} GiB")
    if args.list:
        for _, size, rel in rows:
            print(f"{size:>12}  {rel}")
        return 0
    if not args.url.startswith("http"):
        print("no data link is set: pass --url or set CALF_DATA_URL", file=sys.stderr)
        return 2

    done = failed = 0
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(fetch, args.url, *r): r for r in rows}
        for fut in cf.as_completed(futures):
            _, size, rel = futures[fut]
            try:
                state = fut.result()
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAILED {e}", file=sys.stderr)
                continue
            done += size
            print(f"[{done / total:6.1%}] {state:<10} {rel}", flush=True)
    if failed:
        print(f"{failed} files failed; run the script again to retry", file=sys.stderr)
        return 1
    print("all files are in place")
    return 0


if __name__ == "__main__":
    sys.exit(main())
