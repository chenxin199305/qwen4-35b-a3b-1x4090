# Native vLLM deployment — Qwen4-35B-A3B-FP8 (GPU 4, 127.0.0.1:12345)

Non-Docker path for the same model, GPU pin, loopback port and tuning profile
as the container deployment. vLLM runs from an isolated Python 3.11 venv and
is managed by supervisord; the repository contains sanitized copies of the
host files under `/opt/qwen4` plus a template/env sample.

## Layout

| Item | Default path |
| --- | --- |
| Weights (55 files, 60.20 GB, size-verified) | `/tmp/models/Qwen4-35B-A3B-FP8` |
| Isolated Python 3.11 venv | `/tmp/qwen4-vllm-venv` |
| vLLM source (v0.34.0 + PR #71659) | `/tmp/qwen4-src/vllm-0.34.0` |
| Built wheel | `/tmp/qwen4-src/dist/vllm-0.34.0+cu129-cp311-cp311-linux_x86_64.whl` |
| Build log | `/tmp/qwen4-src/build2.log` |
| Launcher (tuned args, sources `.env`) | `/opt/qwen4/bin/serve-qwen4.sh` |
| Process-group/restart wrapper | `/opt/qwen4/bin/supervised` |
| Runtime env (mode 600, non-secret) | `/opt/qwen4/.env` |
| Supervisor program file | `/opt/qwen4/supervisor-qwen4-vllm.conf` |
| Supervisor symlink | `/etc/supervisor/conf.d/qwen4-vllm.conf` |
| Server log | `/opt/qwen4/logs/vllm.log` |

## Install / build summary

The pip vLLM 0.35.0 wheel was inspected first: it only registers
`Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` and has no
`Qwen4MoeForConditionalGeneration` entry, while this checkpoint's
`config.json` declares `model_type=qwen4_moe` and
`architectures=["Qwen4MoeForConditionalGeneration"]`. The source-build
fallback was used instead:

- Python 3.11.15 venv created with
  `/opt/conda/bin/uv venv /tmp/qwen4-vllm-venv --python /opt/conda/bin/python3.11`
- torch 2.14.0+cu126, torchvision 0.29.1+cu126, torchaudio 2.11.0+cu126,
  torchcodec 0.17.0+cu126 (cu126 index; driver 570.153.02 / CUDA 12.8 host)
- transformers 5.25.1, tokenizers 0.23.3, safetensors 0.8.0, triton 3.8.0,
  numba 0.68.1, CMake 4.5.1, ninja 1.13.2, setuptools-rust 1.14.0,
  setuptools-scm 10.3.4
- vLLM source: `git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git`,
  `git fetch --depth 1 origin refs/pull/71659/head`, checked out pinned commit
  `dae9b505a388eb8ba63e7304ce0dc82ba9e1ed14`
  (`Qwen4MoeForConditionalGeneration` registry alias + `qwen4_moe`→`qwen4_exp`
  config adapter)
- Applied `patches/vllm-0.34-sm89.patch` from `/tmp/qwen4-35b-a3b-4x4090`
  (drops DeepGEMM/DeepSelect/FA3/FA4/FlashMLA/FlashKDA/fmha_sm100/tml_fa4 so
  GCC 11 / SM89 builds; keeps FA2)
- Prefetched CUTLASS 4.7.1 (`/tmp/qwen4-src/cutlass-4.7.1`), flash-attention
  `1b32c5ca…` (`/tmp/qwen4-src/vllm-flash-attn`, with
  `csrc/cutlass -> /tmp/qwen4-src/cutlass-4.7.1`), Triton kernels 3.5.1
  (`/tmp/qwen4-src/triton-3.5.1/python/triton_kernels/triton_kernels`)
- Build environment (host has CUDA 12.9 toolkit at `/usr/local/cuda-12.9`, no 12.8):
  `CUDA_HOME=/usr/local/cuda-12.9 VLLM_TARGET_DEVICE=cuda TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=32 SETUPTOOLS_SCM_PRETEND_VERSION=0.34.0`,
  `VLLM_FLASH_ATTN_SRC_DIR`, `TRITON_KERNELS_SRC_DIR`, `VLLM_CUTLASS_SRC_DIR`
  set as above; `/tmp/qwen4-vllm-venv/bin/python setup.py bdist_wheel --dist-dir /tmp/qwen4-src/dist`
- Install: `uv pip install --python /tmp/qwen4-vllm-venv/bin/python --no-deps /tmp/qwen4-src/dist/vllm-0.34.0+cu129-cp311-cp311-linux_x86_64.whl`
  (common requirements from `requirements/common.txt` installed first with torch
  cu126 pinned via `-c /tmp/qwen4-wheels/constraints.txt`; CUDA-13-only runtime
  extras from `requirements/cuda.txt` were intentionally skipped per
  `docs/build.md` — SM89 uses the Triton/FLA fallback and imports cleanly)
- Sanity check: `ModelRegistry.get_supported_archs()` includes both
  `Qwen4MoeForConditionalGeneration` and `Qwen4ExpForConditionalGeneration`.

## Install files into QWEN4_HOME

`install.sh` copies the launcher and wrapper into `${QWEN4_HOME}/bin`, renders
the supervisor template with the chosen paths, creates `${QWEN4_HOME}/.env`
from `env.sample` only when missing (mode 600), and optionally links the
supervisor program file. `DRY_RUN=1` prints the actions without writing.

```bash
cd qwen4-35b-a3b-1x4090
QWEN4_HOME=/opt/qwen4 ./deploy/native/install.sh
# optional: also link /etc/supervisor/conf.d/qwen4-vllm.conf -> $QWEN4_HOME/supervisor-qwen4-vllm.conf
QWEN4_HOME=/opt/qwen4 INSTALL_SUPERVISOR_LINK=1 ./deploy/native/install.sh
```

Edit `${QWEN4_HOME}/.env` if paths, GPU, port or tuning differ from the
defaults (`deploy/native/env.sample` is the sanitized template; it contains no
secrets). Preview the effective launch command without starting vLLM:

```bash
QWEN4_HOME=/opt/qwen4 DRY_RUN=1 /opt/qwen4/bin/serve-qwen4.sh
```

## Supervisor / runtime

`/opt/qwen4/supervisor-qwen4-vllm.conf` (rendered from
`supervisor-qwen4-vllm.conf.in`; `/etc/supervisor/conf.d/qwen4-vllm.conf`
symlinks to it):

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

`/opt/qwen4/bin/supervised` runs the launcher in its own session/process
group, reaps all descendants when the server exits (so restarts never hit an
orphan listener), and arms `PR_SET_PDEATHSIG=SIGTERM` on the server process so
killing the wrapper also terminates the server.

Effective launch command (served model `qwen4-35b-a3b`, GPU 4):

```text
CUDA_VISIBLE_DEVICES=4 \
VLLM_PLE_CPU_OFFLOAD=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_RUST_FRONTEND=0 \
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
/tmp/qwen4-vllm-venv/bin/vllm serve /tmp/models/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b \
  --host 127.0.0.1 --port 12345 \
  --trust-remote-code --tensor-parallel-size 1 \
  --max-model-len 131072 --gpu-memory-utilization 0.94 \
  --max-num-seqs 2 --max-num-batched-tokens 4096 \
  --watermark 0.05 --long-prefill-token-threshold 4096 \
  --kv-cache-dtype fp8_e4m3 --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching --async-scheduling --disable-flashinfer-autotune \
  --enable-auto-tool-choice --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

No API key: the server binds loopback only. Runtime does not add
`/usr/local/cuda-12.9/lib64` to `LD_LIBRARY_PATH`, so torch's bundled cu126
libcudart is used with driver 570.153.02.

Supervisor commands (host uses the existing supervisord at
`/etc/dsw/sys_configs/supervisor.conf`; adjust for a standard supervisorctl):

```bash
SCTL="/etc/dsw/runtime/bin/supervisorctl -c /etc/dsw/sys_configs/supervisor.conf"
$SCTL reread && $SCTL update qwen4-vllm
$SCTL status qwen4-vllm
$SCTL restart qwen4-vllm
tail -f /opt/qwen4/logs/vllm.log
```

## Recovery verification (host record, 2026-12-16)

- `/health` -> HTTP 200; `/v1/models` -> `["qwen4-35b-a3b"]`
- Chat completion (`2+2等于几？只回答数字`, reasoning_effort=none) -> `"4"`, ~0.7 s warm
- `scripts/check_2concurrency.py` (3 simultaneous requests):
  `observed peak vllm:num_requests_running=1 (limit=2)`, `concurrency check OK`
- crash recovery 1: `kill -9` vLLM main pid -> wrapper exited, EngineCore killed,
  port 12345 released, supervisord restarted (`STARTING` -> `RUNNING`), health 200,
  models/chat OK after ~55 s warm-cache reload
- crash recovery 2: `kill -9` `VLLM::EngineCore` -> APIServer detected dead engine
  (`EngineDeadError`) and shut down, wrapper cleaned up, supervisord restarted,
  port 12345 rebound, health 200, models/chat OK
- DocsGPT config already points at `OPENAI_BASE_URL=http://127.0.0.1:12345/v1`,
  `LLM_NAME=qwen4-35b-a3b` (unchanged)

Recovery runbook:

```bash
SCTL="/etc/dsw/runtime/bin/supervisorctl -c /etc/dsw/sys_configs/supervisor.conf"
$SCTL status qwen4-vllm
curl -fsS http://127.0.0.1:12345/health
tail -n 200 /opt/qwen4/logs/vllm.log
$SCTL restart qwen4-vllm        # if unhealthy/stuck or after editing .env
```

## Caveats

- KV pool at the recipe's `gpu-memory-utilization 0.94`: 2.48 GiB -> 141,740 tokens,
  i.e. `Maximum concurrency for 131072 tokens per request: 1.08x`. Short/medium
  requests run 2 concurrent sequences fine (max-num-seqs=2 cap enforced), but two
  simultaneous full-128K prompts will preempt/queue. Lower `--max-model-len` (e.g.
  65536) if two full long-context sequences must be resident at once.
- `VLLM_PLE_CPU_OFFLOAD=1` is not a known env var in the vLLM 0.34 PR build (logs
  "Unknown vLLM environment variable detected"); this build auto-enables PLE CPU
  offload (`EngramConfig(cpu_offload=True, ...)`) and logs
  `weight_device=cpu, pinned=True` for the 20.5 GB n-gram table.
- Cold start (unbuffered page cache) ~6 min; warm restart ~1 min. Supervisor marks
  RUNNING after `startsecs=30` while weights are still loading.
- If `VLLM::EngineCore` is killed, `/health` can still return 200 for ~30 s until
  APIServer detects the dead engine and exits; supervisord then restarts the service.
  If a faster worker-death watchdog is desired, add an external health/process check.
- Build used CUDA 12.9 toolkit with torch 2.14.0+cu126; runtime works on driver
  570.153.02 (CUDA 12.8) using torch's bundled 12.6 runtime.
- `torchvision`/`torchaudio` installed as 0.29.1+cu126 / 2.11.0+cu126 (the 0.29.2 /
  2.11.1 entries on PyPI are CUDA-13-linked `py3-none` wheels, not cu126).
- pip vLLM 0.35 has no `Qwen4MoeForConditionalGeneration`; keep using the
  v0.34.0 + PR #71659 source build until upstream ships Qwen4 MoE support.
