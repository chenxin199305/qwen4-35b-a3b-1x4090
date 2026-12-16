"""Static checks for the 1x4090 / 2-concurrency deployment configuration."""
from __future__ import annotations

import os
import pathlib
import signal
import stat
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]


def run_serve(env_file: pathlib.Path, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "ENV_FILE": str(env_file)}
    env.update(extra_env or {})
    return subprocess.run(
        ["bash", str(REPO / "scripts/serve.sh")],
        env=env,
        text=True,
        capture_output=True,
    )


def write_env(tmp_path: pathlib.Path, **overrides: str) -> pathlib.Path:
    values = {
        "MODEL_DIR": "/models/Qwen4-35B-A3B-FP8",
        "GPU_ID": "4",
        "BIND_HOST": "127.0.0.1",
        "PORT": "12345",
        "API_KEY_FILE": "",
        "ALLOW_INSECURE": "0",
        "TP_SIZE": "1",
        "MAX_NUM_SEQS": "2",
        "MAX_MODEL_LEN": "131072",
        "GPU_MEM_UTIL": "0.94",
        "MAX_NUM_BATCHED_TOKENS": "4096",
        "KV_CACHE_DTYPE": "fp8_e4m3",
        "INDEXER_KV_DTYPE": "fp8",
        "MTP_K": "3",
    }
    values.update(overrides)
    path = tmp_path / ".env"
    path.write_text("".join(f'{k}="{v}"\n' for k, v in values.items()))
    return path


def test_sample_env_targets_gpu4_and_two_sequences():
    sample = (REPO / ".env.sample").read_text()
    for line in ['GPU_ID="4"', 'MAX_NUM_SEQS="2"', 'TP_SIZE="1"', 'IMAGE="vllm/vllm-openai:qwen4"',
                 'MODEL_ID="Qwen/Qwen4-35B-A3B-FP8"', 'KV_CACHE_DTYPE="fp8_e4m3"']:
        assert line in sample
    assert "nvfp4" in sample  # documented as forbidden on Ada


def test_dry_run_builds_expected_vllm_command(tmp_path):
    env_file = write_env(tmp_path)
    res = run_serve(env_file)
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "vllm/vllm-openai:qwen4" in out
    assert 'device=4' in out
    assert "--tensor-parallel-size 1" in out
    assert "--max-num-seqs 2" in out
    assert "--max-model-len 131072" in out
    assert "--gpu-memory-utilization 0.94" in out
    assert "--max-num-batched-tokens 4096" in out
    assert "--kv-cache-dtype fp8_e4m3" in out
    assert "--attention-config.indexer_kv_dtype fp8" in out
    assert "--enable-prefix-caching" in out
    assert "--async-scheduling" in out
    assert "num_speculative_tokens\\\":3" in out or 'num_speculative_tokens":3' in out
    assert "VLLM_PLE_CPU_OFFLOAD=1" in out


def test_rejects_more_than_two_sequences(tmp_path):
    res = run_serve(write_env(tmp_path, MAX_NUM_SEQS="4"))
    assert res.returncode != 0
    assert "at most 2 concurrent sequences" in res.stderr


def test_rejects_tp_other_than_one(tmp_path):
    res = run_serve(write_env(tmp_path, TP_SIZE="4"))
    assert res.returncode != 0
    assert "TP_SIZE=1" in res.stderr


def test_rejects_nvfp4_kv_on_ada(tmp_path):
    res = run_serve(write_env(tmp_path, KV_CACHE_DTYPE="nvfp4"))
    assert res.returncode != 0
    assert "SM89" in res.stderr


def test_refuses_non_loopback_without_api_key(tmp_path):
    res = run_serve(write_env(tmp_path, BIND_HOST="0.0.0.0"))
    assert res.returncode != 0
    assert "without an API key" in res.stderr


def test_scripts_parse():
    for script in [REPO / "start.sh", REPO / "stop.sh", *sorted((REPO / "scripts").glob("*.sh"))]:
        res = subprocess.run(["bash", "-n", str(script)], text=True, capture_output=True)
        assert res.returncode == 0, f"{script}: {res.stderr}"


def test_sample_env_enables_restart_protection():
    sample = (REPO / ".env.sample").read_text()
    for line in [
        'RESTART_POLICY="unless-stopped"',
        'HEALTH_INTERVAL="30s"',
        'HEALTH_TIMEOUT="10s"',
        'HEALTH_RETRIES="3"',
        'HEALTH_START_PERIOD="1200s"',
        'WATCHDOG_INTERVAL="30"',
        'WATCHDOG_FAILURE_THRESHOLD="1"',
        'WATCHDOG_RESTART_COOLDOWN="60"',
        'START_WATCHDOG="1"',
    ]:
        assert line in sample
    # defaults unchanged
    assert 'GPU_ID="4"' in sample
    assert 'MAX_NUM_SEQS="2"' in sample


def test_dry_run_persistent_container_with_restart_and_healthcheck(tmp_path):
    res = run_serve(write_env(tmp_path))
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "--rm" not in out
    assert "--name qwen4-35b-a3b-1x4090" in out
    assert "--restart unless-stopped" in out
    assert "--health-cmd" in out
    assert "/health" in out
    assert "--health-interval 30s" in out
    assert "--health-timeout 10s" in out
    assert "--health-retries 3" in out
    assert "--health-start-period 1200s" in out


def test_restart_policy_can_be_overridden_and_is_validated(tmp_path):
    res = run_serve(write_env(tmp_path, RESTART_POLICY="always"))
    assert res.returncode == 0, res.stderr
    assert "--restart always" in res.stdout

    bad = run_serve(write_env(tmp_path, RESTART_POLICY="bogus"))
    assert bad.returncode != 0
    assert "unsupported RESTART_POLICY" in bad.stderr


def test_invalid_healthcheck_settings_are_rejected(tmp_path):
    for override in [
        {"HEALTH_INTERVAL": "30"},
        {"HEALTH_TIMEOUT": "nope"},
        {"HEALTH_START_PERIOD": "0s"},
        {"HEALTH_RETRIES": "0"},
    ]:
        res = run_serve(write_env(tmp_path, **override))
        assert res.returncode != 0, override
        assert "health" in res.stderr.lower()


def test_compose_declares_restart_healthcheck_and_defaults():
    text = (REPO / "compose.yaml").read_text()
    assert "vllm/vllm-openai:qwen4" in text
    assert "restart: unless-stopped" in text
    assert "healthcheck:" in text
    assert "/health" in text
    assert 'device_ids: ["${GPU_ID:-4}"]' in text
    assert "${MAX_NUM_SEQS:-2}" in text
    assert "${MAX_MODEL_LEN:-131072}" in text
    assert "${GPU_MEM_UTIL:-0.94}" in text
    assert "${KV_CACHE_DTYPE:-fp8_e4m3}" in text
    assert "VLLM_PLE_CPU_OFFLOAD" in text
    assert "--rm" not in text


def test_install_watchdog_dry_run_renders_systemd_unit(tmp_path):
    env_file = write_env(tmp_path)
    env = {"PATH": "/usr/bin:/bin", "ENV_FILE": str(env_file), "DRY_RUN": "1", "HOME": str(tmp_path)}
    res = subprocess.run(
        ["bash", str(REPO / "scripts/install_watchdog.sh")],
        env=env,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, res.stderr
    assert str(REPO / "scripts/watchdog.sh") in res.stdout
    assert "Restart=always" in res.stdout
    assert "WantedBy=default.target" in res.stdout
    assert not (tmp_path / ".config" / "systemd" / "user" / "qwen4-watchdog.service").exists()


FAKE_DOCKER_SCRIPT = """#!/bin/bash
printf '%s\n' "$*" >>"${FAKE_DOCKER_LOG}"
if [[ -n "${FAKE_DOCKER_LOG_ENV:-}" ]]; then
  printf 'ENV VLLM_API_KEY=%s\n' "${VLLM_API_KEY:-}" >>"${FAKE_DOCKER_LOG}"
fi
case "${1:-}" in
  inspect)
    if [[ "${FAKE_DOCKER_MISSING:-0}" == "1" ]]; then
      exit 1
    fi
    if [[ -n "${FAKE_DOCKER_STATES:-}" ]]; then
      n=0
      if [[ -f "${FAKE_DOCKER_LOG}.state" ]]; then
        n="$(cat "${FAKE_DOCKER_LOG}.state")"
      fi
      n=$((n + 1))
      printf '%s\n' "$n" >"${FAKE_DOCKER_LOG}.state"
      line="$(printf '%s\n' "${FAKE_DOCKER_STATES}" | sed -n "${n}p")"
      if [[ -z "$line" ]]; then
        line="$(printf '%s\n' "${FAKE_DOCKER_STATES}" | tail -n1)"
      fi
      printf '%s\n' "$line"
    else
      printf '%s\n' "${FAKE_DOCKER_STATE:-running healthy 0}"
    fi
    ;;
  restart)
    exit "${FAKE_DOCKER_RESTART_RC:-0}"
    ;;
esac
exit 0
"""


def make_fake_docker(tmp_path: pathlib.Path) -> pathlib.Path:
    fake_docker = tmp_path / "fake-docker"
    fake_docker.write_text(FAKE_DOCKER_SCRIPT)
    fake_docker.chmod(0o755)
    return fake_docker


def run_watchdog(tmp_path: pathlib.Path, **overrides: str):
    env_file = write_env(tmp_path)
    fake_docker = make_fake_docker(tmp_path)
    docker_log = tmp_path / "docker.log"
    env = {
        "PATH": "/usr/bin:/bin",
        "ENV_FILE": str(env_file),
        "DOCKER_BIN": str(fake_docker),
        "FAKE_DOCKER_LOG": str(docker_log),
        "WATCHDOG_INTERVAL": "0",
        "WATCHDOG_ITERATIONS": "1",
        "WATCHDOG_PID_FILE": str(tmp_path / "watchdog.pid"),
        "WATCHDOG_LOCK_FILE": str(tmp_path / "watchdog.lock"),
        "LOG_DIR": str(tmp_path / "state"),
    }
    env.update(overrides)
    res = subprocess.run(
        ["bash", str(REPO / "scripts/watchdog.sh")],
        env=env,
        text=True,
        capture_output=True,
    )
    calls = docker_log.read_text() if docker_log.exists() else ""
    return res, calls


def test_watchdog_restarts_unhealthy_container(tmp_path):
    res, calls = run_watchdog(tmp_path, FAKE_DOCKER_STATE="running unhealthy 0")
    assert res.returncode == 0, res.stderr
    assert "restarting container qwen4-35b-a3b-1x4090" in res.stdout
    assert "restart -t 90 qwen4-35b-a3b-1x4090" in calls
    assert not (tmp_path / "watchdog.pid").exists()


def test_watchdog_leaves_healthy_container_alone(tmp_path):
    res, calls = run_watchdog(tmp_path, FAKE_DOCKER_STATE="running healthy 0")
    assert res.returncode == 0, res.stderr
    assert "restart" not in calls
    assert "state: running/healthy/restarts=0" in res.stdout


def test_watchdog_exited_container_is_restarted(tmp_path):
    res, calls = run_watchdog(tmp_path, FAKE_DOCKER_STATE="exited none 2")
    assert res.returncode == 0, res.stderr
    assert "restart -t 90 qwen4-35b-a3b-1x4090" in calls


def test_watchdog_respects_failure_threshold(tmp_path):
    first = tmp_path / "first"
    first.mkdir()
    res_one, calls_one = run_watchdog(
        first,
        FAKE_DOCKER_STATE="running unhealthy 0",
        WATCHDOG_FAILURE_THRESHOLD="2",
        WATCHDOG_ITERATIONS="1",
    )
    assert res_one.returncode == 0, res_one.stderr
    assert "restart" not in calls_one

    second = tmp_path / "second"
    second.mkdir()
    res_two, calls_two = run_watchdog(
        second,
        FAKE_DOCKER_STATE="running unhealthy 0",
        WATCHDOG_FAILURE_THRESHOLD="2",
        WATCHDOG_ITERATIONS="2",
    )
    assert res_two.returncode == 0, res_two.stderr
    assert "restart -t 90 qwen4-35b-a3b-1x4090" in calls_two


def test_watchdog_restart_cooldown_prevents_storm(tmp_path):
    res, calls = run_watchdog(
        tmp_path,
        FAKE_DOCKER_STATE="running unhealthy 0",
        WATCHDOG_ITERATIONS="3",
        WATCHDOG_RESTART_COOLDOWN="600",
    )
    assert res.returncode == 0, res.stderr
    assert calls.count("restart") == 1
    assert "restart cooldown active" in res.stderr


def test_watchdog_dry_run_does_not_restart(tmp_path):
    res, calls = run_watchdog(tmp_path, FAKE_DOCKER_STATE="running unhealthy 0", DRY_RUN="1")
    assert res.returncode == 0, res.stderr
    assert "restart" not in calls
    assert "DRY_RUN: would restart container" in res.stdout


def test_watchdog_ignores_missing_container(tmp_path):
    res, calls = run_watchdog(tmp_path, FAKE_DOCKER_MISSING="1")
    assert res.returncode == 0, res.stderr
    assert "restart" not in calls
    assert "state: missing/none/restarts=0" in res.stdout


def test_start_and_stop_manage_watchdog():
    start = (REPO / "start.sh").read_text()
    stop = (REPO / "stop.sh").read_text()
    assert "scripts/watchdog.sh" in start
    assert "START_WATCHDOG" in start
    assert "stop_watchdog" in stop
    assert "--remove" in stop


def test_start_and_stop_dry_run(tmp_path):
    env_file = write_env(tmp_path)
    env = {"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "ENV_FILE": str(env_file)}
    start = subprocess.run(["bash", str(REPO / "start.sh")], env=env, text=True, capture_output=True)
    assert start.returncode == 0, start.stderr
    assert "--restart unless-stopped" in start.stdout
    stop = subprocess.run(["bash", str(REPO / "stop.sh")], env=env, text=True, capture_output=True)
    assert stop.returncode == 0, stop.stderr
    assert "DRY_RUN=1" in stop.stdout
    assert "qwen4-35b-a3b-1x4090" in stop.stdout


def test_caller_env_overrides_env_file(tmp_path):
    env_file = write_env(tmp_path, START_WATCHDOG="1", GPU_ID="4")
    env = {
        "PATH": "/usr/bin:/bin",
        "ENV_FILE": str(env_file),
        "START_WATCHDOG": "0",
        "GPU_ID": "7",
    }
    res = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1/scripts/lib/common.sh"; printf "%s %s\n" "$START_WATCHDOG" "$GPU_ID"',
            "--",
            str(REPO),
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "0 7"
    serve = run_serve(env_file, {"GPU_ID": "7"})
    assert serve.returncode == 0, serve.stderr
    assert "device=7" in serve.stdout


def test_start_dry_run_respects_caller_start_watchdog_zero(tmp_path):
    env_file = write_env(tmp_path, START_WATCHDOG="1")
    env = {
        "PATH": "/usr/bin:/bin",
        "DRY_RUN": "1",
        "ENV_FILE": str(env_file),
        "START_WATCHDOG": "0",
    }
    res = subprocess.run(["bash", str(REPO / "start.sh")], env=env, text=True, capture_output=True)
    assert res.returncode == 0, res.stderr
    assert "without watchdog (START_WATCHDOG=0)" in res.stdout
    assert "and watchdog" not in res.stdout

    default_env = {"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "ENV_FILE": str(env_file)}
    res_default = subprocess.run(["bash", str(REPO / "start.sh")], env=default_env, text=True, capture_output=True)
    assert res_default.returncode == 0, res_default.stderr
    assert "would start container qwen4-35b-a3b-1x4090 and watchdog" in res_default.stdout


def test_compose_wrapper_enforces_bind_auth_guard(tmp_path):
    env_file = write_env(tmp_path, BIND_HOST="0.0.0.0")
    env = {"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "ENV_FILE": str(env_file)}
    res = subprocess.run(
        ["bash", str(REPO / "scripts/compose.sh"), "up", "-d"],
        env=env,
        text=True,
        capture_output=True,
    )
    assert res.returncode != 0
    assert "without an API key" in res.stderr
    assert "compose" not in res.stdout

    insecure_env_file = write_env(tmp_path, BIND_HOST="0.0.0.0", ALLOW_INSECURE="1")
    insecure_env = {"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "ENV_FILE": str(insecure_env_file)}
    res_insecure = subprocess.run(
        ["bash", str(REPO / "scripts/compose.sh"), "up", "-d"],
        env=insecure_env,
        text=True,
        capture_output=True,
    )
    assert res_insecure.returncode == 0, res_insecure.stderr
    assert "compose -f" in res_insecure.stdout
    assert "up -d" in res_insecure.stdout


def test_compose_wrapper_loads_api_key_file_and_exports_key(tmp_path):
    key_file = tmp_path / "api-key"
    key_file.write_text("super-secret-token\n")
    env_file = write_env(tmp_path, BIND_HOST="0.0.0.0", API_KEY_FILE=str(key_file))
    fake_docker = make_fake_docker(tmp_path)
    docker_log = tmp_path / "docker.log"
    env = {
        "PATH": "/usr/bin:/bin",
        "ENV_FILE": str(env_file),
        "DOCKER_BIN": str(fake_docker),
        "FAKE_DOCKER_LOG": str(docker_log),
        "FAKE_DOCKER_LOG_ENV": "1",
    }
    res = subprocess.run(
        ["bash", str(REPO / "scripts/compose.sh"), "up", "-d"],
        env=env,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, res.stderr
    log = docker_log.read_text()
    assert "compose -f" in log
    assert "up -d" in log
    assert "ENV VLLM_API_KEY=super-secret-token" in log
    assert "super-secret-token" not in res.stdout
    assert "super-secret-token" not in res.stderr

    dry_env = dict(env)
    dry_env["DRY_RUN"] = "1"
    dry = subprocess.run(
        ["bash", str(REPO / "scripts/compose.sh"), "up", "-d"],
        env=dry_env,
        text=True,
        capture_output=True,
    )
    assert dry.returncode == 0, dry.stderr
    assert "VLLM_API_KEY=<redacted>" in dry.stdout
    assert "super-secret-token" not in dry.stdout


def test_watchdog_exits_promptly_on_sigterm(tmp_path):
    env_file = write_env(tmp_path)
    fake_docker = make_fake_docker(tmp_path)
    docker_log = tmp_path / "docker.log"
    pid_file = tmp_path / "watchdog.pid"
    env = {
        "PATH": "/usr/bin:/bin",
        "ENV_FILE": str(env_file),
        "DOCKER_BIN": str(fake_docker),
        "FAKE_DOCKER_LOG": str(docker_log),
        "FAKE_DOCKER_STATE": "running healthy 0",
        "WATCHDOG_INTERVAL": "60",
        "WATCHDOG_ITERATIONS": "0",
        "WATCHDOG_PID_FILE": str(pid_file),
        "WATCHDOG_LOCK_FILE": str(tmp_path / "watchdog.lock"),
        "LOG_DIR": str(tmp_path / "state"),
    }
    proc = subprocess.Popen(
        ["bash", str(REPO / "scripts/watchdog.sh")],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.time() + 5
        while not pid_file.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert pid_file.exists(), "watchdog did not publish its pid file"
        time.sleep(0.2)
        started = time.time()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5)
        elapsed = time.time() - started
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    stderr = proc.stderr.read() if proc.stderr else ""
    assert proc.returncode == 0, stderr
    assert elapsed < 2.0, f"watchdog took {elapsed:.2f}s to exit on SIGTERM"
    assert not pid_file.exists()


NATIVE = REPO / "deploy" / "native"


def write_native_env(tmp_path: pathlib.Path, **overrides: str) -> pathlib.Path:
    values = {
        "VENV": "/tmp/qwen4-vllm-venv",
        "MODEL_PATH": "/tmp/models/Qwen4-35B-A3B-FP8",
        "SERVED_MODEL_NAME": "qwen4-35b-a3b",
        "CUDA_VISIBLE_DEVICES": "4",
        "CUDA_HOME": "/usr/local/cuda-12.9",
        "BIND_HOST": "127.0.0.1",
        "PORT": "12345",
        "TENSOR_PARALLEL_SIZE": "1",
        "MAX_MODEL_LEN": "131072",
        "GPU_MEMORY_UTILIZATION": "0.94",
        "MAX_NUM_SEQS": "2",
        "MAX_NUM_BATCHED_TOKENS": "4096",
        "WATERMARK": "0.05",
        "LONG_PREFILL_TOKEN_THRESHOLD": "4096",
        "KV_CACHE_DTYPE": "fp8_e4m3",
        "INDEXER_KV_DTYPE": "fp8",
        "MTP_K": "3",
        "ENABLE_PREFIX_CACHING": "1",
        "ASYNC_SCHEDULING": "1",
        "DISABLE_FLASHINFER_AUTOTUNE": "1",
        "VLLM_PLE_CPU_OFFLOAD": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "VLLM_USE_RUST_FRONTEND": "0",
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN": "1",
        "API_KEY_FILE": "",
        "ALLOW_INSECURE": "0",
    }
    values.update(overrides)
    path = tmp_path / "native.env"
    path.write_text("".join(f'{k}="{v}"\n' for k, v in values.items()))
    return path


def run_native_serve(env_file: pathlib.Path, extra_env: dict | None = None) -> subprocess.CompletedProcess:
    env = {"PATH": "/usr/bin:/bin", "DRY_RUN": "1", "QWEN4_ENV_FILE": str(env_file)}
    env.update(extra_env or {})
    return subprocess.run(
        ["bash", str(NATIVE / "serve-qwen4.sh")],
        env=env,
        text=True,
        capture_output=True,
    )


def _pid_alive(pid: int) -> bool:
    try:
        state = pathlib.Path(f"/proc/{pid}/stat").read_text().split()[2]
    except FileNotFoundError:
        return False
    return state != "Z"


def test_native_scripts_parse_and_wrapper_compiles():
    for script in sorted(NATIVE.glob("*.sh")):
        res = subprocess.run(["bash", "-n", str(script)], text=True, capture_output=True)
        assert res.returncode == 0, f"{script}: {res.stderr}"
    supervised = NATIVE / "supervised"
    compile(supervised.read_text(), str(supervised), "exec")


def test_native_env_sample_defaults_and_no_secrets():
    sample = (NATIVE / "env.sample").read_text()
    for line in [
        'VENV="/tmp/qwen4-vllm-venv"',
        'MODEL_PATH="/tmp/models/Qwen4-35B-A3B-FP8"',
        'SERVED_MODEL_NAME="qwen4-35b-a3b"',
        'CUDA_VISIBLE_DEVICES="4"',
        'BIND_HOST="127.0.0.1"',
        'PORT="12345"',
        'TENSOR_PARALLEL_SIZE="1"',
        'MAX_MODEL_LEN="131072"',
        'GPU_MEMORY_UTILIZATION="0.94"',
        'MAX_NUM_SEQS="2"',
        'MAX_NUM_BATCHED_TOKENS="4096"',
        'KV_CACHE_DTYPE="fp8_e4m3"',
        'INDEXER_KV_DTYPE="fp8"',
        'MTP_K="3"',
        'VLLM_PLE_CPU_OFFLOAD="1"',
    ]:
        assert line in sample
    active = [line for line in sample.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    assert not any("KEY=" in line and not line.startswith("API_KEY_FILE=\"\"") for line in active)
    assert "VLLM_API_KEY" not in "\n".join(active)


def test_native_dry_run_builds_expected_vllm_command(tmp_path):
    res = run_native_serve(write_native_env(tmp_path))
    assert res.returncode == 0, res.stderr
    out = res.stdout
    assert "CUDA_VISIBLE_DEVICES=4" in out
    assert "VLLM_PLE_CPU_OFFLOAD=1" in out
    assert "VLLM_USE_FLASHINFER_SAMPLER=0" in out
    assert "VLLM_USE_RUST_FRONTEND=0" in out
    assert "VLLM_ALLOW_LONG_MAX_MODEL_LEN=1" in out
    assert "/tmp/qwen4-vllm-venv/bin/vllm serve" in out
    assert "/tmp/models/Qwen4-35B-A3B-FP8" in out
    assert "--served-model-name qwen4-35b-a3b" in out
    assert "--host 127.0.0.1 --port 12345" in out
    assert "--trust-remote-code" in out
    assert "--tensor-parallel-size 1" in out
    assert "--max-num-seqs 2" in out
    assert "--max-model-len 131072" in out
    assert "--gpu-memory-utilization 0.94" in out
    assert "--max-num-batched-tokens 4096" in out
    assert "--watermark 0.05" in out
    assert "--long-prefill-token-threshold 4096" in out
    assert "--kv-cache-dtype fp8_e4m3" in out
    assert "--attention-config.indexer_kv_dtype fp8" in out
    assert "--enable-prefix-caching" in out
    assert "--async-scheduling" in out
    assert "--disable-flashinfer-autotune" in out
    assert "--enable-auto-tool-choice" in out
    assert "--reasoning-parser qwen4" in out
    assert "--tool-call-parser qwen4" in out
    assert "num_speculative_tokens\\\":3" in out or 'num_speculative_tokens":3' in out
    assert "--rm" not in out


def test_native_env_sample_runs_dry_run(tmp_path):
    res = run_native_serve(NATIVE / "env.sample")
    assert res.returncode == 0, res.stderr
    assert "--max-num-seqs 2" in res.stdout
    assert "--max-model-len 131072" in res.stdout
    assert "--port 12345" in res.stdout


def test_native_rejects_unsupported_guards(tmp_path):
    cases = [
        ({"MAX_NUM_SEQS": "4"}, "at most 2 concurrent sequences"),
        ({"TENSOR_PARALLEL_SIZE": "2"}, "TENSOR_PARALLEL_SIZE=1"),
        ({"KV_CACHE_DTYPE": "nvfp4"}, "SM89"),
        ({"BIND_HOST": "0.0.0.0"}, "without an API key"),
        ({"MTP_K": "9"}, "MTP_K must be"),
        ({"CUDA_VISIBLE_DEVICES": "4,5"}, "single GPU index"),
    ]
    for override, needle in cases:
        res = run_native_serve(write_native_env(tmp_path, **override))
        assert res.returncode != 0, override
        assert needle in res.stderr, (override, res.stderr)


def test_native_caller_env_overrides_env_file(tmp_path):
    env_file = write_native_env(tmp_path, PORT="12345", MAX_NUM_SEQS="2", GPU_MEMORY_UTILIZATION="0.94")
    res = run_native_serve(env_file, {"PORT": "12399", "MAX_NUM_SEQS": "1", "GPU_MEMORY_UTILIZATION": "0.90"})
    assert res.returncode == 0, res.stderr
    assert "--port 12399" in res.stdout
    assert "--max-num-seqs 1" in res.stdout
    assert "--gpu-memory-utilization 0.9" in res.stdout


def test_native_api_key_file_exports_and_redacts(tmp_path):
    key_file = tmp_path / "api-key"
    key_file.write_text("super-secret-token\n")
    env_file = write_native_env(tmp_path, BIND_HOST="0.0.0.0", API_KEY_FILE=str(key_file))
    res = run_native_serve(env_file)
    assert res.returncode == 0, res.stderr
    assert "VLLM_API_KEY=<redacted>" in res.stdout
    assert "super-secret-token" not in res.stdout
    assert "super-secret-token" not in res.stderr


def test_native_mtp_zero_omits_speculative_config(tmp_path):
    res = run_native_serve(write_native_env(tmp_path, MTP_K="0"))
    assert res.returncode == 0, res.stderr
    assert "--speculative-config" not in res.stdout


def test_native_supervisor_template_and_install_dry_run(tmp_path):
    conf = (NATIVE / "supervisor-qwen4-vllm.conf.in").read_text()
    for line in [
        "[program:qwen4-vllm]",
        "command=@QWEN4_HOME@/bin/supervised @QWEN4_HOME@/bin/serve-qwen4.sh",
        "directory=@QWEN4_HOME@",
        "priority=40",
        "autostart=true",
        "autorestart=true",
        "startsecs=30",
        "startretries=999999",
        "stopasgroup=true",
        "killasgroup=true",
        "stopsignal=TERM",
        "stopwaitsecs=60",
        "stdout_logfile=@QWEN4_HOME@/logs/vllm.log",
        'environment=HOME="@SUPERVISOR_HOME@",TZ="@SUPERVISOR_TZ@",PYTHONUNBUFFERED="1"',
    ]:
        assert line in conf

    home = tmp_path / "opt-qwen4"
    env = {
        "PATH": "/usr/bin:/bin",
        "QWEN4_HOME": str(home),
        "SUPERVISOR_HOME": "/home/tester",
        "SUPERVISOR_TZ": "Asia/Shanghai",
        "SUPERVISOR_LINK_DIR": str(tmp_path / "conf.d"),
        "INSTALL_SUPERVISOR_LINK": "1",
        "DRY_RUN": "1",
    }
    res = subprocess.run(["bash", str(NATIVE / "install.sh")], env=env, text=True, capture_output=True)
    assert res.returncode == 0, res.stderr
    assert "DRY_RUN=1" in res.stdout
    assert str(home / "bin/serve-qwen4.sh") in res.stdout
    assert str(home / "bin/supervised") in res.stdout
    assert str(home / "supervisor-qwen4-vllm.conf") in res.stdout
    assert str(home / ".env") in res.stdout
    assert not home.exists()
    assert not (tmp_path / "conf.d").exists()


def test_native_install_into_home_preserves_env(tmp_path):
    home = tmp_path / "opt-qwen4"
    link_dir = tmp_path / "conf.d"
    env = {
        "PATH": "/usr/bin:/bin",
        "QWEN4_HOME": str(home),
        "SUPERVISOR_HOME": "/home/tester",
        "SUPERVISOR_TZ": "Asia/Shanghai",
        "SUPERVISOR_LINK_DIR": str(link_dir),
        "INSTALL_SUPERVISOR_LINK": "1",
    }
    res = subprocess.run(["bash", str(NATIVE / "install.sh")], env=env, text=True, capture_output=True)
    assert res.returncode == 0, res.stderr
    serve = home / "bin/serve-qwen4.sh"
    supervised = home / "bin/supervised"
    assert serve.is_file() and os.access(serve, os.X_OK)
    assert supervised.is_file() and os.access(supervised, os.X_OK)
    conf = (home / "supervisor-qwen4-vllm.conf").read_text()
    assert f"command={home}/bin/supervised {home}/bin/serve-qwen4.sh" in conf
    assert f"directory={home}" in conf
    assert f"stdout_logfile={home}/logs/vllm.log" in conf
    assert 'environment=HOME="/home/tester",TZ="Asia/Shanghai",PYTHONUNBUFFERED="1"' in conf
    assert "@QWEN4_HOME@" not in conf and "@SUPERVISOR_HOME@" not in conf and "@SUPERVISOR_TZ@" not in conf
    env_file = home / ".env"
    assert env_file.is_file()
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert 'CUDA_VISIBLE_DEVICES="4"' in env_file.read_text()
    link = link_dir / "qwen4-vllm.conf"
    assert link.is_symlink()
    assert link.resolve() == (home / "supervisor-qwen4-vllm.conf").resolve()

    env_file.write_text("MARKER=keep\n")
    res_again = subprocess.run(["bash", str(NATIVE / "install.sh")], env=env, text=True, capture_output=True)
    assert res_again.returncode == 0, res_again.stderr
    assert env_file.read_text() == "MARKER=keep\n"
    assert "keeping existing" in res_again.stdout


def test_native_supervised_wrapper_propagates_exit_and_reaps_group(tmp_path):
    supervised = NATIVE / "supervised"
    res = subprocess.run(
        [sys.executable, str(supervised), "/bin/sh", "-c", "exit 7"],
        text=True,
        capture_output=True,
    )
    assert res.returncode == 7, res.stderr

    pidfile = tmp_path / "child.pid"
    res_bg = subprocess.run(
        [
            sys.executable,
            str(supervised),
            "/bin/bash",
            "-c",
            'sleep 30 & echo $! > "$PIDFILE"; exit 0',
        ],
        env={"PATH": "/usr/bin:/bin", "PIDFILE": str(pidfile)},
        text=True,
        capture_output=True,
    )
    assert res_bg.returncode == 0, res_bg.stderr
    pid = int(pidfile.read_text().strip())
    deadline = time.time() + 3
    while time.time() < deadline:
        if not _pid_alive(pid):
            break
        time.sleep(0.05)
    else:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        raise AssertionError("descendant survived supervised wrapper exit")


def test_docs_document_native_deployment():
    readme = (REPO / "README.md").read_text()
    ops = (REPO / "docs/operations.md").read_text()
    native_readme = (NATIVE / "README.md").read_text()
    assert "deploy/native" in readme
    assert "deploy/native" in ops
    for needle in [
        "Qwen4MoeForConditionalGeneration",
        "v0.34.0",
        "PR #71659",
        "1.08x",
        "6 min",
        "supervisorctl",
        "autorestart=true",
        "fp8_e4m3",
    ]:
        assert needle in ops, needle
        assert needle in native_readme, needle
    assert "deploy/native/env.sample" in (REPO / ".env.sample").read_text()
