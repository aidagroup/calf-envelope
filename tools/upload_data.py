#!/usr/bin/env python3
"""Upload the files of DATA_FILES.tsv to a Yandex Disk folder (maintainers only).

    YADISK_TOKEN_FILE=/path/to/token python tools/upload_data.py disk:/CALF_checkpoints

Files that are already on the disk with the right md5 are skipped.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://cloud-api.yandex.net/v1/disk/resources"
TOKEN = Path(os.environ["YADISK_TOKEN_FILE"]).read_text().strip()


def call(method: str, url: str, data=None, auth=True, timeout=600):
    req = urllib.request.Request(url, data=data, method=method)
    if auth:
        req.add_header("Authorization", f"OAuth {TOKEN}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    return json.loads(body) if body else {}


def q(**kw) -> str:
    return urllib.parse.urlencode(kw)


def mkdirs(remote_dirs: list[str]) -> None:
    for d in sorted(remote_dirs, key=len):
        try:
            call("PUT", f"{API}?{q(path=d)}")
        except urllib.error.HTTPError as e:
            if e.code != 409:  # already exists
                raise


def remote_md5(path: str):
    try:
        return call("GET", f"{API}?{q(path=path, fields='md5,size')}").get("md5")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def upload(base: str, digest: str, size: int, rel: str, retries: int = 6) -> str:
    remote = f"{base}/{rel}"
    last = None
    for attempt in range(retries):
        try:
            if remote_md5(remote) == digest:
                return "ok"
            href = call("GET", f"{API}/upload?{q(path=remote, overwrite='true')}")["href"]
            with open(ROOT / rel, "rb") as f:
                req = urllib.request.Request(href, data=f, method="PUT")
                req.add_header("Content-Length", str(size))
                urllib.request.urlopen(req, timeout=3600).read()
            for _ in range(30):  # the disk computes the md5 asynchronously
                m = remote_md5(remote)
                if m == digest:
                    return "uploaded"
                if m is not None:
                    raise IOError("md5 mismatch after upload")
                time.sleep(2)
            raise IOError("file did not appear")
        except (urllib.error.URLError, IOError, KeyError, TimeoutError) as e:
            last = e
            time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"{rel}: {last}")


def main() -> int:
    base = sys.argv[1].rstrip("/")
    rows = []
    for line in (ROOT / "DATA_FILES.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            d, s, rel = line.split("\t")
            rows.append((d, int(s), rel))
    dirs = set()
    for _, _, rel in rows:
        p = Path(rel).parent
        while str(p) != ".":
            dirs.add(f"{base}/{p}")
            p = p.parent
    mkdirs(list(dirs))
    total = sum(r[1] for r in rows)
    done = failed = 0
    with cf.ThreadPoolExecutor(int(os.environ.get("JOBS", "4"))) as pool:
        futures = {pool.submit(upload, base, *r): r for r in rows}
        for fut in cf.as_completed(futures):
            _, size, rel = futures[fut]
            try:
                state = fut.result()
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAILED {e}", flush=True)
                continue
            done += size
            print(f"[{done / total:6.1%}] {state:<9} {rel}", flush=True)
    print(f"finished, failed={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
