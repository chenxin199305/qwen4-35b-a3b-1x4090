# Qwen4-35B-A3B-FP8 on 1x RTX 4090 48GB (GPU 4, max 2 concurrent)

Deployment recipe for the official `Qwen/Qwen4-35B-A3B-FP8` checkpoint with the
official `vllm/vllm-openai:qwen4` image on a single modded 48GB RTX 4090,
pinned to **GPU 4** and tuned for **at most 2 concurrent requests**.

## Why this configuration

- **Official FP8 checkpoint** (`Qwen/Qwen4-35B-A3B-FP8`): ~39.7GB GPU-resident
  weights, byte-identical model, no community quantization risk.
- **PLE host offload** (`VLLM_PLE_CPU_OFFLOAD=1`): the 20.5GB n-gram table stays
  in system RAM, freeing VRAM for KV cache.
- **Max 2 concurrent sequences** (`--max-num-seqs 2`): vLLM keeps at most 2
  sequences running; additional requests queue. With only 2 slots, decode is
  memory-bound, so native MTP speculative decoding (`MTP_K=3`) is enabled.
- **128K context** (`--max-model-len 131072`): 2 × 128K FP8 KV cache plus
  fixed GDN state fits in the remaining ~5–6GiB of the 48GB card.
- **FP8 KV cache** (`fp8_e4m3` + fp8 indexer cache): Ada/SM89 has no native
  FP4; `nvfp4` KV is rejected by the launcher.
- **Prefix caching + async scheduling**: multi-turn/agent requests reuse the
  shared prefix, useful even at concurrency 2.

See [docs/operations.md](docs/operations.md) for the full parameter table,
memory budget, tuning ladder and validation record.

## Requirements

| Item | Requirement |
|---|---|
| GPU | 1x RTX 4090 48GB (this host reports 46,068 MiB), GPU index **4** |
| CPU / RAM | x86_64, 64GiB+ RAM, 128GiB recommended (20.5GB PLE pinned host RAM) |
| Disk | ~80GiB free for the 60.2GB checkpoint and container image (on this host use /tmp; / has only ~13GiB free) |
| Driver | NVIDIA driver 570.153.02+ (CUDA 12.8+), Docker + NVIDIA container toolkit |
| Image | `vllm/vllm-openai:qwen4` |
| Model | `Qwen/Qwen4-35B-A3B-FP8` (55 files, 60.20GB) |

## Quick start

```bash
cp .env.sample .env
# Edit MODEL_DIR / PORT / GPU_ID if needed. Defaults: GPU_ID=4, PORT=12345,
# MAX_NUM_SEQS=2, MAX_MODEL_LEN=131072.

./scripts/download.sh          # ModelScope download + per-file size verification
docker pull vllm/vllm-openai:qwen4
./start.sh --wait              # cold load can take several minutes
./scripts/healthcheck.sh
./scripts/smoke.sh
python3 scripts/check_2concurrency.py
```

Stop / logs:

```bash
docker logs -f qwen4-35b-a3b-1x4090
./stop.sh
```

Check the exact launch command without starting anything:

```bash
DRY_RUN=1 ./scripts/serve.sh
```

## Client call

```bash
curl http://127.0.0.1:12345/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

Served model id is `qwen4-35b-a3b`. Reasoning effort accepts `xhigh`, `high`
(default), `low`, or `none` (use `"none"` to disable thinking on vLLM).

## Repository layout

```text
.env.sample                  configuration template (copy to .env)
start.sh / stop.sh           background start (--wait for /health) and stop
scripts/serve.sh             docker run command + parameter validation (DRY_RUN=1)
scripts/download.py/.sh      ModelScope parallel downloader + size verification
scripts/healthcheck.sh       /health, /v1/models, GPU 4 occupancy
scripts/smoke.sh             minimal chat completion
scripts/check_2concurrency.py  3 simultaneous requests, asserts peak running <= 2
docs/operations.md           operations, parameter rationale, tuning ladder
tests/test_deploy.py         static config / dry-run checks
```

## Notes

- The version of vLLM in `vllm/vllm-openai:qwen4` is the official Qwen4
  recipe image; don't substitute a pip `vllm` wheel unless you have verified
  Qwen4 (`qwen4_moe`) support and the SM89 fallback on Ada.
- If startup fails with OOM or the KV pool is unexpectedly small, follow the
  tuning ladder in `docs/operations.md`.
