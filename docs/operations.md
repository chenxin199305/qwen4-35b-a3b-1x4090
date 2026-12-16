# Operations and tuning

## Target

- GPU: index 4, RTX 4090 48GB (reports 46,068 MiB ≈ 45GiB)
- Image: `vllm/vllm-openai:qwen4`
- Model: `Qwen/Qwen4-35B-A3B-FP8` (official, ModelScope/HF, 55 files, 60.20GB)
- Concurrency: hard cap 2 (`--max-num-seqs 2`); extra requests queue
- Context ceiling: 131,072 tokens (`--max-model-len 131072`)

## Selected launch flags and rationale

| Flag / env | Value | Rationale |
|---|---|---|
| `--gpus` | `"device=4"` | Pin the container to GPU 4 only (this host has GPUs 0–4). |
| `--tensor-parallel-size` | `1` | One card; TP1 avoids NCCL/communication overhead. |
| `--max-num-seqs` | `2` | Hard concurrency limit for this deployment; larger values rejected by `serve.sh`. |
| `--max-model-len` | `131072` | 2 concurrent 128K requests need ~2.5GiB FP8 KV + ~0.4GiB indexer/GDN state. |
| `--gpu-memory-utilization` | `0.94` | ~42.3GiB of the 45GiB card; leaves ~2GiB for CUDA/driver non-torch memory and retains ~3–5GiB KV headroom. Lower to 0.92 on OOM, raise to 0.95 only after checking KV pool. |
| `--max-num-batched-tokens` | `4096` | Caps prefill activation memory; 2 concurrent long prompts stay within budget. |
| `--kv-cache-dtype` | `fp8_e4m3` | ~10KiB/token (128K ≈ 1.25GiB per seq). RTX 4090 is Ada SM89: no native NVFP4; do not use `nvfp4` KV. |
| `--attention-config.indexer_kv_dtype` | `fp8` | FP8 QSA indexer cache, same reason. |
| `--speculative-config` | `method=mtp`, `num_speculative_tokens=3`, `index_share_for_mtp_iteration=true` | Native MTP head; low-concurrency (1–2) decode is memory-bound, so draft-and-verify is the main speed lever. Set `MTP_K=0` if VRAM is too tight. |
| `--enable-prefix-caching` | on | Reuses system prompt/tool history across turns; low overhead. |
| `--async-scheduling` / `--watermark 0.05` | on | Overlaps scheduling with model execution; validated in the 4x4090 recipe. |
| `--long-prefill-token-threshold 4096` | 4096 | Chunk long prefills consistently with `max-num-batched-tokens`. |
| `--disable-flashinfer-autotune` | on | Faster cold startup; remove for max prefill throughput after a baseline exists. |
| `--enable-auto-tool-choice --reasoning-parser qwen4 --tool-call-parser qwen4` | on | Enables Qwen4 reasoning/tool-call parsing for OpenAI clients. |
| `VLLM_PLE_CPU_OFFLOAD=1` | on | Keeps the 20.5GB n-gram table in host RAM (needs 64GiB+ RAM). |
| `VLLM_USE_FLASHINFER_SAMPLER=0` | on | Avoids FlashInfer sampler on Ada/SM89. |
| `VLLM_USE_RUST_FRONTEND=0` | on | Matches the validated 4x4090 recipe (Python frontend). |
| `--ipc=host`, `--shm-size=16g` | on | vLLM shared-memory workers. |
| `--restart` | `unless-stopped` | Persistent named container; Docker restarts it on process exit/crash (including after daemon restart) unless explicitly stopped. `--rm` is no longer used. |
| `--health-cmd` | python3 HTTP GET `/health` inside container | Marks the container `unhealthy` if vLLM stops answering `/health`; checked every 30s, timeout 10s, 3 retries. |
| `--health-start-period` | `1200s` | Cold model load can take many minutes; failed probes during startup do not mark the container unhealthy (matches `start.sh --wait` 20min budget). |

## Memory budget (48GB card, 46,068 MiB)

| Component | Estimate |
|---|---:|
| FP8 GPU weights (trunk + MTP + vision + scales) | ~37GiB |
| CUDA/graphs/activations/runtime | ~3–4GiB |
| Remaining KV pool at `GPU_MEM_UTIL=0.94` | ~4–5GiB |
| FP8 KV per token (10 layers × 2 KV heads × 256 × 2 × 1B) | 10 KiB |
| 128K tokens × 2 concurrent | ~2.5GiB |
| QSA indexer FP8 + fixed GDN state (2 seqs) | ~0.4–0.5GiB |

Note: this card reports 46,068 MiB, about 3GiB less than some other 48GB 4090
reports (49,140 MiB). Defaults are chosen conservatively for this card; check
the actual `KV cache size` and `maximum concurrency for ...` lines in the
startup log.

## Tuning ladder

Inspect the startup log first:

```bash
docker logs qwen4-35b-a3b-1x4090 2>&1 | grep -Ei "kv cache|gpu blocks|maximum concurrency|available memory|error|oom"
```

1. **Startup OOM / CUDA OOM during profiling**
   - Lower `GPU_MEM_UTIL` to `0.92`, then `0.90`.
   - Lower `MAX_NUM_BATCHED_TOKENS` to `2048`.
   - Set `MTP_K=0` to remove speculative draft buffers.
   - Lower `MAX_MODEL_LEN` to `65536` if still failing.
2. **Starts, but KV pool too small for 2 × 128K**
   - Read the log's `maximum concurrency for 131072 tokens per request` value.
   - If below 2, lower `MAX_MODEL_LEN` to `98304` or `65536`, or raise
     `GPU_MEM_UTIL` to `0.95` only if no OOM occurs.
3. **Want faster prefill (after stability is proven)**
   - Set `DISABLE_FLASHINFER_AUTOTUNE=0` (slower startup, better prefill).
   - Try `MAX_NUM_BATCHED_TOKENS=8192` if VRAM headroom permits.
4. **Want faster decode**
   - Keep `MTP_K=3` (try `2` or `4` only with A/B and identical VRAM checks).
5. **Want longer single-request context (1–2 concurrent)**
   - Raise `MAX_MODEL_LEN` toward `262144` only if the startup KV pool shows
     room; 2 × 256K needs ~5.2GiB KV + ~0.8GiB state, at the edge of this card.

## Operations

```bash
# Start in background and wait for /health (also launches the watchdog)
./start.sh --wait

# Logs
docker logs -f qwen4-35b-a3b-1x4090
tail -f "$LOG_DIR/watchdog.log"

# Health / model list / GPU 4 / container health / watchdog status
./scripts/healthcheck.sh

# Smoke test (single request)
./scripts/smoke.sh

# Concurrency cap check (3 simultaneous requests; expects peak running <= 2)
python3 scripts/check_2concurrency.py

# Stop watchdog + container (persistent container is kept stopped for inspection)
./stop.sh

# Stop and remove the container
./stop.sh --remove

# Print docker command without running
DRY_RUN=1 ./scripts/serve.sh
```

If `BIND_HOST` is changed from loopback, put the API key in `API_KEY_FILE`
(or `VLLM_API_KEY`) — `serve.sh` refuses to bind a non-loopback address
without one unless `ALLOW_INSECURE=1`.

Variables provided on the command line override `.env`, so
`START_WATCHDOG=0 ./start.sh` (and `GPU_ID=... ./scripts/serve.sh`, etc.) work
even when `.env` also sets them.

## Crash protection and recovery

Three layers protect the deployment:

1. **Docker restart policy** (`RESTART_POLICY=unless-stopped`): the container
   is persistent and named `qwen4-35b-a3b-1x4090` (no `--rm`). If vLLM exits
   (crash, OOM, CUDA fault), Docker restarts it automatically, including after
   a Docker daemon restart. An explicit `docker stop` / `docker compose down`
   is respected and not undone by the policy.
2. **Docker healthcheck**: every `HEALTH_INTERVAL=30s` the container runs
   `python3 -c ... urlopen('http://127.0.0.1:8000/health')` with a 10s timeout.
   After `HEALTH_RETRIES=3` consecutive failures (after the 20min
   `HEALTH_START_PERIOD` cold-load grace) the container becomes `unhealthy`.
   Healthcheck alone does **not** restart anything.
3. **Watchdog** (`scripts/watchdog.sh`): started in the background by
   `start.sh` (disable with `START_WATCHDOG=0`), or run as a systemd user unit.
   It polls `docker inspect` every `WATCHDOG_INTERVAL=30s`; when the container
   is `unhealthy` (or `exited`/`dead`) for `WATCHDOG_FAILURE_THRESHOLD=1`
   consecutive checks it runs `docker restart -t 90`, with
   `WATCHDOG_RESTART_COOLDOWN=60s` between restarts to prevent restart storms.
   It records its PID/lock in `$LOG_DIR/watchdog.pid` / `.lock` and refuses a
   duplicate instance. `DRY_RUN=1` prints the would-be restart instead.

Systemd user unit (auto-start watchdog, also after reboot if lingering is
enabled):

```bash
./scripts/install_watchdog.sh          # writes ~/.config/systemd/user/qwen4-watchdog.service
systemctl --user status qwen4-watchdog.service
journalctl --user -u qwen4-watchdog.service -f
loginctl enable-linger "$USER"         # start at boot without an interactive login
./scripts/install_watchdog.sh --uninstall
```

`install_watchdog.sh --uninstall` removes the unit; `DRY_RUN=1 ./scripts/install_watchdog.sh`
prints the rendered unit without installing.

Compose path (`compose.yaml` declares the same image, GPU 4 pin, tuning flags,
`restart: unless-stopped` and healthcheck, reading the same `.env` values).
Use the `scripts/compose.sh` frontend:

```bash
./scripts/compose.sh up -d
./scripts/compose.sh ps
./scripts/compose.sh logs -f
./scripts/compose.sh down
```

`scripts/compose.sh` sources `.env` (caller env wins), enforces the same
non-loopback API-key guard as `serve.sh`, and exports `VLLM_API_KEY` from
`API_KEY_FILE` (or `VLLM_API_KEY`) before invoking `docker compose`. Raw
`docker compose up -d` cannot read `API_KEY_FILE` contents and does not run
the guard: keep the default loopback `BIND_HOST` or set `VLLM_API_KEY` in
`.env`/the environment when using raw compose. The wrapper does not start the
watchdog; run `scripts/watchdog.sh` (or the systemd unit) alongside compose,
or rely on `start.sh` for the scripted path. Compose also skips `serve.sh`'s
tuning guards, so keep `.env` within `TP_SIZE=1`, `MAX_NUM_SEQS<=2`, and FP8 KV
on Ada.

### Recovery runbook

Inspect state first:

```bash
docker inspect --format 'status={{.State.Status}} health={{if .State.Health}}{{.State.Health.Status}}{{end}} restarts={{.RestartCount}} exit={{.State.ExitCode}} oom={{.State.OOMKilled}}' qwen4-35b-a3b-1x4090
docker logs --tail 200 qwen4-35b-a3b-1x4090
./scripts/healthcheck.sh
```

| Symptom | What happens / what to do |
|---|---|
| Container exits (crash / OOM / CUDA fault) | `restart: unless-stopped` restarts it; check `RestartCount`, `ExitCode`, `OOMKilled` and logs. If it crash-loops, `./stop.sh`, follow the tuning ladder (e.g. lower `GPU_MEM_UTIL`, `MAX_NUM_BATCHED_TOKENS`, `MTP_K=0`), then `./start.sh --wait`. |
| Container running but `/health` fails | Docker marks it `unhealthy`; the watchdog restarts it after the threshold. If the watchdog is not running (`./scripts/healthcheck.sh` reports it), start it via `start.sh` or `install_watchdog.sh`, or restart manually: `docker restart -t 90 qwen4-35b-a3b-1x4090`. |
| Watchdog reports "restart cooldown active" | Expected while repeated restarts happen faster than `WATCHDOG_RESTART_COOLDOWN`; fix the underlying startup failure instead of raising the cooldown. |
| Host reboot / Docker daemon restart | Docker restarts the persistent `unless-stopped` container when the daemon is back. The watchdog systemd user unit starts at login (or boot with lingering) and resumes monitoring. |
| Need a clean reconfigure | `./stop.sh --remove` stops the watchdog, stops and removes the container, then edit `.env` and `./start.sh --wait`. |
| Stop all protection intentionally | `./stop.sh` stops the watchdog and container. The stopped container is retained for inspection; `./stop.sh --remove` deletes it. If using compose: `systemctl --user stop qwen4-watchdog.service; ./scripts/compose.sh down`. |

Notes:

- `start.sh` refuses to start when the container is already running; remove
  stale containers via `./stop.sh --remove`.
- `docker restart` resets the health status to `starting`; the 20min start
  period prevents the watchdog from restarting it mid-load. The watchdog still
  catches `exited`/`dead` states immediately (after its threshold).
- Keep `$LOG_DIR` on persistent disk so `watchdog.log` and `watchdog.pid`
  survive across restarts.

## Native deployment (non-Docker)

When Docker is unavailable, the host runs the same model on GPU 4 at
`127.0.0.1:12345` from an isolated Python 3.11 venv managed by the existing
supervisord. Sanitized copies of the host files live in `deploy/native/`
(`serve-qwen4.sh`, `supervised`, `supervisor-qwen4-vllm.conf.in`,
`env.sample`, `install.sh`, `README.md`).

### Install / build summary

- **Why source build**: the pip vLLM 0.35.0 wheel only registers
  `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` and lacks
  `Qwen4MoeForConditionalGeneration`, while the checkpoint's `config.json`
  declares `model_type=qwen4_moe` and
  `architectures=["Qwen4MoeForConditionalGeneration"]`. Use the source
  fallback: vLLM v0.34.0 + PR #71659 at pinned commit
  `dae9b505a388eb8ba63e7304ce0dc82ba9e1ed14` (`Qwen4MoeForConditionalGeneration`
  registry alias + `qwen4_moe`→`qwen4_exp` config adapter).
- **Venv**: Python 3.11.15 at `/tmp/qwen4-vllm-venv`; torch 2.14.0+cu126,
  torchvision 0.29.1+cu126, torchaudio 2.11.0+cu126, torchcodec 0.17.0+cu126;
  transformers 5.25.1, tokenizers 0.23.3, safetensors 0.8.0, triton 3.8.0,
  numba 0.68.1, CMake 4.5.1, ninja 1.13.2, setuptools-rust 1.14.0,
  setuptools-scm 10.3.4.
- **Patch / deps**: apply `patches/vllm-0.34-sm89.patch` from
  `/tmp/qwen4-35b-a3b-4x4090` (drops DeepGEMM/DeepSelect/FA3/FA4/FlashMLA/
  FlashKDA/fmha_sm100/tml_fa4 so GCC 11 / SM89 builds; keeps FA2); prefetch
  CUTLASS 4.7.1, flash-attention `1b32c5ca…` (with `csrc/cutlass ->
  cutlass-4.7.1`) and Triton kernels 3.5.1.
- **Build**: `CUDA_HOME=/usr/local/cuda-12.9 VLLM_TARGET_DEVICE=cuda
  TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=32 SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0`
  plus `VLLM_FLASH_ATTN_SRC_DIR`, `TRITON_KERNELS_SRC_DIR`,
  `VLLM_CUTLASS_SRC_DIR`;
  `/tmp/qwen4-vllm-venv/bin/python setup.py bdist_wheel --dist-dir /tmp/qwen4-src/dist`.
- **Install**: `uv pip install --python /tmp/qwen4-vllm-venv/bin/python --no-deps
  /tmp/qwen4-src/dist/vllm-0.34.0+cu129-cp311-cp311-linux_x86_64.whl` after
  installing `requirements/common.txt` with torch cu126 pinned via
  `-c /tmp/qwen4-wheels/constraints.txt`; CUDA-13-only extras from
  `requirements/cuda.txt` were skipped per `docs/build.md` (SM89 uses the
  Triton/FLA fallback and imports cleanly).
- **Sanity check**: `ModelRegistry.get_supported_archs()` includes both
  `Qwen4MoeForConditionalGeneration` and `Qwen4ExpForConditionalGeneration`.

### Files and installation

Host layout (defaults; `QWEN4_HOME` relocates it):

| Item | Path |
| --- | --- |
| Weights (55 files, 60.20 GB) | `/tmp/models/Qwen4-35B-A3B-FP8` |
| Venv | `/tmp/qwen4-vllm-venv` |
| vLLM source / wheel / build log | `/tmp/qwen4-src/` |
| Launcher | `/opt/qwen4/bin/serve-qwen4.sh` |
| Process-group wrapper | `/opt/qwen4/bin/supervised` |
| Runtime env (mode 600, non-secret) | `/opt/qwen4/.env` |
| Supervisor program file | `/opt/qwen4/supervisor-qwen4-vllm.conf` |
| Supervisor symlink | `/etc/supervisor/conf.d/qwen4-vllm.conf` |
| Server log | `/opt/qwen4/logs/vllm.log` |

```bash
# install launcher, wrapper, rendered supervisor conf and .env (only if missing)
QWEN4_HOME=/opt/qwen4 ./deploy/native/install.sh
QWEN4_HOME=/opt/qwen4 INSTALL_SUPERVISOR_LINK=1 ./deploy/native/install.sh
# edit /opt/qwen4/.env (template: deploy/native/env.sample; no secrets)
DRY_RUN=1 /opt/qwen4/bin/serve-qwen4.sh
```

The launcher sources `${QWEN4_ENV_FILE:-$QWEN4_HOME/.env}` with caller
environment variables taking precedence, exports `CUDA_VISIBLE_DEVICES`,
`CUDA_HOME`, `PATH`, `VLLM_PLE_CPU_OFFLOAD=1`,
`VLLM_USE_FLASHINFER_SAMPLER=0`, `VLLM_USE_RUST_FRONTEND=0`,
`VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` and runs `$VENV/bin/vllm serve` with the
same tuned flags as the Docker recipe (`--max-num-seqs 2`,
`--max-model-len 131072`, `--gpu-memory-utilization 0.94`,
`--max-num-batched-tokens 4096`, `--kv-cache-dtype fp8_e4m3`,
`--attention-config.indexer_kv_dtype fp8`, MTP k=3, prefix caching, async
scheduling, `--disable-flashinfer-autotune`, Qwen4 reasoning/tool parsers).
Set `DRY_RUN=1` to print `install.sh`'s planned actions.

### Supervisor commands and recovery

The template renders to:

```ini
[program:qwen4-vllm]
command=/opt/qwen4/bin/supervised /opt/qwen4/bin/serve-qwen4.sh
directory=/opt/qwen4
priority=40
autostart=true
autorestart=true
startsecs=30
startretries=999999
stopasgroup=true
killasgroup=true
stopsignal=TERM
stopwaitsecs=60
stdout_logfile=/opt/qwen4/logs/vllm.log
stdout_logfile_maxbytes=100MB
stdout_logfile_backups=10
redirect_stderr=true
environment=HOME="/root",TZ="Asia/Shanghai",PYTHONUNBUFFERED="1"
```

The host uses the existing supervisord
(`/etc/dsw/sys_configs/supervisor.conf`); adjust the `supervisorctl` path for a
standard install:

```bash
SCTL="/etc/dsw/runtime/bin/supervisorctl -c /etc/dsw/sys_configs/supervisor.conf"
$SCTL reread && $SCTL update qwen4-vllm
$SCTL status qwen4-vllm
$SCTL restart qwen4-vllm
tail -f /opt/qwen4/logs/vllm.log
```

`bin/supervised` runs the launcher in its own session/process group, reaps all
descendants when the server exits (no orphan listener on restart), and arms
`PR_SET_PDEATHSIG=SIGTERM` on the server so killing the wrapper also terminates
vLLM. `autorestart=true` plus `startretries=999999` lets supervisord restart on
both exit and crash; `stopwaitsecs=60` bounds graceful shutdown.

Recovery verification recorded on the host (2026-12-16):

- `/health` -> HTTP 200; `/v1/models` -> `["qwen4-35b-a3b"]`
- chat completion (`2+2等于几？只回答数字`, reasoning_effort=none) -> `"4"`,
  ~0.7 s warm
- `scripts/check_2concurrency.py` (3 simultaneous requests): observed peak
  `vllm:num_requests_running=1 (limit=2)`, `concurrency check OK`
- `kill -9` vLLM main pid -> wrapper exited, EngineCore killed, port 12345
  released, supervisord restarted (`STARTING` -> `RUNNING`), health 200,
  models/chat OK after ~55 s warm-cache reload
- `kill -9` `VLLM::EngineCore` -> APIServer detected dead engine
  (`EngineDeadError`) and shut down, wrapper cleaned up, supervisord restarted,
  port 12345 rebound, health 200, models/chat OK
- DocsGPT already points at `OPENAI_BASE_URL=http://127.0.0.1:12345/v1` and
  `LLM_NAME=qwen4-35b-a3b`

Recovery runbook:

```bash
SCTL="/etc/dsw/runtime/bin/supervisorctl -c /etc/dsw/sys_configs/supervisor.conf"
$SCTL status qwen4-vllm
curl -fsS http://127.0.0.1:12345/health
tail -n 200 /opt/qwen4/logs/vllm.log
$SCTL restart qwen4-vllm        # if unhealthy/stuck or after editing .env
```

### Native caveats

- **KV pool 1.08x at 131k**: at `gpu-memory-utilization 0.94` the pool is
  2.48 GiB -> 141,740 tokens, i.e.
  `Maximum concurrency for 131072 tokens per request: 1.08x`. Short/medium
  requests run 2 concurrent sequences fine (`--max-num-seqs 2` enforced), but
  two simultaneous full-128K prompts will preempt/queue. Lower
  `--max-model-len` (e.g. 65536) if two full long-context sequences must be
  resident at once.
- **Cold start ~6 min** (unbuffered page cache), warm restart ~1 min.
  Supervisor marks RUNNING after `startsecs=30` while weights are still
  loading.
- `VLLM_PLE_CPU_OFFLOAD=1` is not a known env var in the vLLM 0.34 PR build
  (logs "Unknown vLLM environment variable detected"); the build auto-enables
  PLE CPU offload (`EngramConfig(cpu_offload=True, ...)`) and logs
  `weight_device=cpu, pinned=True` for the 20.5 GB n-gram table.
- If `VLLM::EngineCore` is killed, `/health` can still return 200 for ~30 s
  until APIServer detects the dead engine and exits; supervisord then restarts
  the service.
- **pip vLLM 0.35 lacks Qwen4Moe** (`Qwen4MoeForConditionalGeneration`); keep
  using the v0.34.0 + PR #71659 source build until upstream ships support.
- Build used CUDA 12.9 toolkit with torch 2.14.0+cu126; runtime works on driver
  570.153.02 (CUDA 12.8) via torch's bundled 12.6 runtime. Do not add
  `/usr/local/cuda-12.9/lib64` to `LD_LIBRARY_PATH`.
- No API key by default: the server binds loopback only. For a non-loopback
  bind set `API_KEY_FILE` (or `VLLM_API_KEY`); `serve-qwen4.sh` refuses an
  unauthenticated non-loopback bind unless `ALLOW_INSECURE=1`.

## Model download

`./scripts/download.sh` uses the ModelScope API (Hugging Face is often
unreachable on this host), downloads with resume/retries, and verifies every
file against the API-reported size. `--check-only` verifies an existing
directory:

```bash
python3 scripts/download.py --local-dir "$MODEL_DIR" --check-only
python3 scripts/download.py --local-dir "$MODEL_DIR" --list
```

## Validation record

Static checks (run on this host at 2026-12-16):

- `bash -n` on all shell scripts (`start.sh`, `stop.sh`, `scripts/*.sh`,
  `deploy/native/*.sh`): passed.
- `pytest tests/test_deploy.py`: 39 passed — verifies `.env.sample` defaults
  (GPU 4, max 2 seqs, TP 1, FP8 KV, official image/model, restart/watchdog
  settings), dry-run docker/vLLM argument construction (persistent named
  container: no `--rm`, `--restart unless-stopped`, `--health-cmd` and
  health timings), rejection of `MAX_NUM_SEQS > 2`, `TP_SIZE != 1`, `nvfp4`
  KV on Ada, unauthenticated non-loopback binds, invalid restart policy and
  healthcheck durations, compose.yaml static settings, systemd unit rendering,
  caller-env-over-.env precedence (including `START_WATCHDOG=0 ./start.sh`),
  compose wrapper guard/API_KEY_FILE -> VLLM_API_KEY export, and watchdog
  behavior using a fake docker binary (unhealthy/exited restart, healthy
  no-op, threshold/cooldown, DRY_RUN, missing container, prompt SIGTERM exit).
  Native path checks cover `deploy/native/serve-qwen4.sh` DRY_RUN flags and
  guards (max 2 seqs, TP 1, FP8-only KV, MTP_K, single GPU, loopback auth
  guard, caller-env precedence, API_KEY_FILE export/redaction),
  `supervisor-qwen4-vllm.conf.in` placeholders/restart settings, `install.sh`
  DRY_RUN and temp-home installation (preserves existing `.env`, mode 600,
  supervisor symlink), `supervised` wrapper exit-code propagation / process
  group reaping, env sample defaults and doc references.
- `DRY_RUN=1 ./scripts/serve.sh`: verified generated docker command includes
  `--gpus "device=4"`, `--max-num-seqs 2`, `--tensor-parallel-size 1`,
  `--max-model-len 131072`, `--gpu-memory-utilization 0.94`,
  `--max-num-batched-tokens 4096`, `--kv-cache-dtype fp8_e4m3`,
  `--attention-config.indexer_kv_dtype fp8`, MTP config,
  `VLLM_PLE_CPU_OFFLOAD=1`, `--restart unless-stopped`, and the Docker
  healthcheck flags, with no `--rm`.

The native (non-Docker) path was verified live on the host on 2026-12-16
(see [Native deployment](#native-deployment-non-docker)); the repository
copies are checked statically, via `DRY_RUN`, and by installing into a
temporary `QWEN4_HOME`.

Not run on this host: full container startup, live Docker restart policy /
healthcheck execution, and live benchmark — the host has no Docker daemon
(`/var/run/docker.sock` absent), Docker Hub is unreachable, and the 60GB
checkpoint was not downloaded here (ModelScope single-stream throughput
~12MB/s). The watchdog was exercised against a fake `docker` CLI only. On the
deployment host run:

```bash
docker pull vllm/vllm-openai:qwen4
./scripts/download.sh
./start.sh --wait && ./scripts/healthcheck.sh && ./scripts/smoke.sh
python3 scripts/check_2concurrency.py
```

Record the startup log's KV-cache line and the concurrency-check output in
this file after the first live boot.
