"""Static checks for the 1x4090 / 2-concurrency deployment configuration."""
from __future__ import annotations

import pathlib
import subprocess
import sys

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
