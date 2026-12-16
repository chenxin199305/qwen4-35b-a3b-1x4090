# Qwen4-35B-A3B-FP8 on 1x RTX 4090 48GB (GPU 4, max 2 concurrent)

Deployment recipe for the official `Qwen/Qwen4-35B-A3B-FP8` checkpoint with the
official `vllm/vllm-openai:qwen4` image on a single modded 48GB RTX 4090,
pinned to **GPU 4** and tuned for **at most 2 concurrent requests**.

Two deployment paths share the same model, GPU pin, port and tuning:

- **Container (default)**: `compose.yaml`, `start.sh`, `scripts/serve.sh` with
  `vllm/vllm-openai:qwen4`.
- **Native (no Docker)**: source-built vLLM 0.34.0 + PR #71659 in an isolated
  venv, managed by supervisord. Scripts, templates and runbook live in
  [`deploy/native/`](deploy/native/README.md).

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
./start.sh --wait              # cold load can take several minutes; starts watchdog
./scripts/healthcheck.sh
./scripts/smoke.sh
python3 scripts/check_2concurrency.py
```

Stop / logs:

```bash
docker logs -f qwen4-35b-a3b-1x4090
tail -f "$LOG_DIR/watchdog.log"
./stop.sh                      # stops watchdog + container (keeps container)
./stop.sh --remove             # also removes the container
```

## Crash protection

The container is persistent (`--name qwen4-35b-a3b-1x4090`, no `--rm`,
`restart: unless-stopped`) and carries a Docker healthcheck against
`http://127.0.0.1:8000/health` (`HEALTH_START_PERIOD=1200s` for cold load).

- **Process crash / OOM exit**: Docker restarts the container (`unless-stopped`).
- **Hung process (running but unhealthy)**: Docker does not restart unhealthy
  containers, so `start.sh` launches `scripts/watchdog.sh` in the background
  (pid/lock in `$LOG_DIR/watchdog.pid`, log in `$LOG_DIR/watchdog.log`). The
  watchdog polls container state and runs `docker restart -t 90` when the
  health status is `unhealthy` (or the container is `exited`/`dead`), with a
  60s cooldown to avoid restart storms.
- **Host reboot / daemon restart**: Docker starts the container again after
  the daemon comes back. For the watchdog too, install the systemd user unit:

```bash
./scripts/install_watchdog.sh          # renders deploy/systemd + enable --now
loginctl enable-linger "$USER"         # optional: start watchdog at boot
./scripts/install_watchdog.sh --uninstall
```

`compose.yaml` provides the same persistent container, GPU pin, tuning
profile, restart policy and healthcheck declaratively. Use the
`scripts/compose.sh` frontend, which enforces the same non-loopback API-key
guard as `serve.sh` and resolves `API_KEY_FILE` into `VLLM_API_KEY`:

```bash
./scripts/compose.sh up -d
./scripts/compose.sh ps
./scripts/compose.sh logs -f
./scripts/compose.sh down
```

Raw `docker compose up -d` cannot read `API_KEY_FILE` contents or run the
auth guard, so only use it with the default loopback bind or with
`VLLM_API_KEY` set in `.env`/the environment.

Command-line environment variables override `.env` (for example
`START_WATCHDOG=0 ./start.sh` disables the watchdog even when `.env` sets
`START_WATCHDOG="1"`). If systemd or compose manages the watchdog/container,
use `START_WATCHDOG=0 ./start.sh` to avoid launching a second watchdog instance
(the PID/lock guard also refuses duplicates). See
[docs/operations.md](docs/operations.md#crash-protection-and-recovery) for the
full recovery runbook.

Check the exact launch command without starting anything:

```bash
DRY_RUN=1 ./scripts/serve.sh
```

## Native deployment (no Docker)

When Docker or the official image is unavailable, the native path runs the same
model on GPU 4 at `127.0.0.1:12345` from a Python 3.11 venv under supervisord.
The pip vLLM 0.35 wheel lacks `Qwen4MoeForConditionalGeneration`, so the host
used a source build of vLLM v0.34.0 + PR #71659 (commit
`dae9b505a388eb8ba63e7304ce0dc82ba9e1ed14`) with the SM89 patch, installed into
`/tmp/qwen4-vllm-venv`. Sanitized copies of the host launcher, process-group
wrapper, supervisor config template and env sample are in
[`deploy/native/`](deploy/native/README.md); the full install/build summary,
recovery verification and caveats are in
[docs/operations.md](docs/operations.md#native-deployment-non-docker).

```bash
./scripts/download.sh          # same weights at /tmp/models/Qwen4-35B-A3B-FP8
# build/install the v0.34.0 + PR #71659 wheel into /tmp/qwen4-vllm-venv (see deploy/native/README.md)
QWEN4_HOME=/opt/qwen4 INSTALL_SUPERVISOR_LINK=1 ./deploy/native/install.sh
# edit /opt/qwen4/.env if paths/port/tuning differ (template: deploy/native/env.sample)
DRY_RUN=1 /opt/qwen4/bin/serve-qwen4.sh   # preview effective command

SCTL="/etc/dsw/runtime/bin/supervisorctl -c /etc/dsw/sys_configs/supervisor.conf"
$SCTL reread && $SCTL update qwen4-vllm
$SCTL status qwen4-vllm
$SCTL restart qwen4-vllm
tail -f /opt/qwen4/logs/vllm.log
```

`supervisord` runs `/opt/qwen4/bin/supervised /opt/qwen4/bin/serve-qwen4.sh`
with `autorestart=true`; the wrapper runs vLLM in its own process group, reaps
descendants on exit, and uses `PR_SET_PDEATHSIG` so a killed wrapper does not
leave an orphan listener. Host notes: cold start is ~6 min (warm restart ~1
min), and the KV pool at `gpu-memory-utilization 0.94` gives
`Maximum concurrency for 131072 tokens per request: 1.08x` (2.48 GiB ->
141,740 tokens), so two simultaneous full-128K prompts queue; short/medium
requests run 2 concurrent sequences fine.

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
compose.yaml                 declarative deployment (restart + healthcheck)
start.sh / stop.sh           start (--wait, launches watchdog) / stop container+watchdog
scripts/serve.sh             docker run command + parameter validation (DRY_RUN=1)
scripts/compose.sh           compose frontend: bind-auth guard + API_KEY_FILE -> VLLM_API_KEY
scripts/watchdog.sh          unhealthy/down detector -> docker restart with cooldown
scripts/install_watchdog.sh  install/uninstall the systemd user unit
deploy/systemd/              qwen4-watchdog.service.in template
deploy/native/               native (non-Docker) path: serve-qwen4.sh, supervised, env.sample,
                             supervisor-qwen4-vllm.conf.in, install.sh, README.md runbook
scripts/download.py/.sh      ModelScope parallel downloader + size verification
scripts/healthcheck.sh       /health, /v1/models, GPU 4, container health, watchdog
scripts/smoke.sh             minimal chat completion
scripts/check_2concurrency.py  3 simultaneous requests, asserts peak running <= 2
docs/operations.md           operations, recovery, parameter rationale, tuning ladder
tests/test_deploy.py         static config / dry-run / watchdog checks
```

## Notes

- The version of vLLM in `vllm/vllm-openai:qwen4` is the official Qwen4
  recipe image; don't substitute a pip `vllm` wheel unless you have verified
  Qwen4 (`qwen4_moe`) support and the SM89 fallback on Ada.
- If startup fails with OOM or the KV pool is unexpectedly small, follow the
  tuning ladder in `docs/operations.md`.
