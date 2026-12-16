#!/usr/bin/env python3
"""Download Qwen4-35B-A3B-FP8 from ModelScope with size verification."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://modelscope.cn/api/v1/models/{model_id}/repo/files?Recursive=true"
RESOLVE = "https://modelscope.cn/models/{model_id}/resolve/master/{path}"


def fetch_manifest(model_id: str) -> list[dict]:
    url = API.format(model_id=model_id)
    with urllib.request.urlopen(url, timeout=60) as resp:
        data = json.load(resp)
    files = []
    for item in data["Data"]["Files"]:
        if item.get("Type") == "tree" or item.get("Path", "").endswith("/"):
            continue
        files.append({"path": item["Path"], "size": int(item.get("Size", 0))})
    return sorted(files, key=lambda f: f["path"])


def download_file(item: dict, model_id: str, root: Path, retries: int = 5) -> tuple[str, int]:
    rel, expected = item["path"], item["size"]
    dest = root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected:
        return rel, 0
    url = RESOLVE.format(model_id=model_id, path=urllib.parse.quote(rel))
    got = 0
    for attempt in range(1, retries + 1):
        try:
            have = dest.stat().st_size if dest.exists() else 0
            if have > expected:
                dest.unlink()
                have = 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "ab" if have else "wb") as out:
                while True:
                    chunk = resp.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    got += len(chunk)
            size = dest.stat().st_size
            if size != expected:
                raise IOError(f"size mismatch: got {size}, expected {expected}")
            return rel, got
        except Exception as exc:  # noqa: BLE001
            if attempt == retries:
                raise RuntimeError(f"failed to download {rel}: {exc}") from exc
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"unreachable: {rel}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    files = fetch_manifest(args.model_id)
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files, {total / 1e9:.2f} GB total")
    if args.list:
        for f in files:
            print(f"{f['size']:>14}  {f['path']}")
        return 0

    root = Path(args.local_dir).expanduser().resolve()
    if not args.check_only:
        root.mkdir(parents=True, exist_ok=True)
        failed = []
        done_bytes = 0
        start = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download_file, f, args.model_id, root): f for f in files}
            for fut in concurrent.futures.as_completed(futures):
                f = futures[fut]
                try:
                    rel, n = fut.result()
                    done_bytes += n
                    print(f"[ok] {rel} (+{n / 1e6:.1f} MB)", flush=True)
                except Exception as exc:  # noqa: BLE001
                    failed.append((f["path"], str(exc)))
                    print(f"[FAIL] {f['path']}: {exc}", file=sys.stderr, flush=True)
        if failed:
            print(f"{len(failed)} downloads failed", file=sys.stderr)
            return 1
        print(f"download complete in {time.time() - start:.1f}s")

    missing = []
    for f in files:
        p = root / f["path"]
        size = p.stat().st_size if p.exists() else -1
        if size != f["size"]:
            missing.append((f["path"], size, f["size"]))
    if missing:
        for path, got, want in missing[:20]:
            print(f"[mismatch] {path}: got {got}, want {want}", file=sys.stderr)
        print(f"{len(missing)} files missing or mismatched", file=sys.stderr)
        return 1
    print(f"verified {len(files)} files, {total / 1e9:.2f} GB in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
