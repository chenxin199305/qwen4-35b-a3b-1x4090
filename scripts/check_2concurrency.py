#!/usr/bin/env python3
"""Verify that at most 2 requests run concurrently against the served model.

Sends 3 simultaneous chat completions and samples vLLM's /metrics gauge
`vllm:num_requests_running`; fails if the observed peak exceeds 2.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.request

RUNNING_RE = re.compile(r"vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)")


def request_json(url: str, data: dict | None, headers: dict, timeout: int) -> dict:
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:12345")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--requests", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--expected-max-running", type=float, default=2.0)
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    stop = threading.Event()
    peak = [0.0]

    def sample_metrics() -> None:
        while not stop.is_set():
            try:
                req = urllib.request.Request(f"{base}/metrics", headers=headers)
                with urllib.request.urlopen(req, timeout=5) as resp:
                    text = resp.read().decode()
                vals = [float(m) for m in RUNNING_RE.findall(text)]
                if vals:
                    peak[0] = max(peak[0], max(vals))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.2)

    sampler = threading.Thread(target=sample_metrics, daemon=True)
    sampler.start()

    def chat(i: int) -> float:
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": f"Say the number {i} and nothing else."}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "reasoning_effort": "none",
        }
        t0 = time.time()
        out = request_json(f"{base}/v1/chat/completions", payload, headers, timeout=600)
        assert out["choices"][0]["message"].get("content") is not None
        return time.time() - t0

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.requests) as pool:
        latencies = list(pool.map(chat, range(args.requests)))
    wall = time.time() - t0
    time.sleep(0.5)
    stop.set()
    sampler.join(timeout=5)

    print(f"requests={args.requests} wall={wall:.2f}s latencies={[round(x, 2) for x in latencies]}")
    print(f"observed peak vllm:num_requests_running={peak[0]:.0f} (limit={args.expected_max_running:.0f})")
    if peak[0] > args.expected_max_running:
        print("FAIL: concurrency exceeded the configured limit")
        return 1
    if peak[0] == 0:
        print("WARN: /metrics gauge was not observed; verify --max-num-seqs 2 in the startup log")
    print("concurrency check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
