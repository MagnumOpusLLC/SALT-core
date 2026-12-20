#!/usr/bin/env python3
"""No-model contract for Gemma startup policy controls and readback."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import sys


ROOT = Path(__file__).resolve().parents[2]
os.environ["SALT_GEMMA_PLATFORM_RECIPE"] = "ec2"
os.environ.pop("SALT_GEMMA_MTP_SOURCE", None)

BACKEND = ROOT / "server" / "model" / "gemma4_backend.py"
SERVE = ROOT / "server" / "serve.py"

backend_spec = importlib.util.spec_from_file_location(
    "salt_gemma4_launch_policy_backend", BACKEND,
)
assert backend_spec is not None and backend_spec.loader is not None
backend = importlib.util.module_from_spec(backend_spec)
sys.modules[backend_spec.name] = backend
backend_spec.loader.exec_module(backend)

serve_spec = importlib.util.spec_from_file_location(
    "salt_gemma4_launch_policy_serve", SERVE,
)
assert serve_spec is not None and serve_spec.loader is not None
serve = importlib.util.module_from_spec(serve_spec)
serve_spec.loader.exec_module(serve)


def args(n=None, x=None, f=None, q=None, expert=None, memory=None):
    return SimpleNamespace(
        gemma_target_route_n=n,
        gemma_target_x=x,
        gemma_target_route_f=f,
        gemma_target_route_q=q,
        gemma_expert_budget_gb=expert,
        gemma_memory_limit_gb=memory,
    )


def main() -> None:
    key = "SALT_TEXT_MANIFEST_DUMP"
    os.environ.pop(key, None)
    assert key not in backend.Gemma4Backend._clean_env()
    for value in ("", "0", "/tmp/example-manifest.txt"):
        os.environ[key] = value
        expected = value if value not in ("", "0") else None
        assert backend.Gemma4Backend._clean_env().get(key) == expected
    del os.environ[key]
    parsed = serve.build_parser().parse_args([
        "--backend", "gemma4",
        "--gemma-target-route-n", "4",
        "--gemma-target-x", "4",
        "--gemma-target-route-f", "2",
        "--gemma-target-route-q", "3",
        "--gemma-expert-budget-gb", "3",
        "--gemma-memory-limit-gb", "7.5",
    ])
    assert (
        parsed.gemma_target_route_n,
        parsed.gemma_target_x,
        parsed.gemma_target_route_f,
        parsed.gemma_target_route_q,
        parsed.gemma_expert_budget_gb,
        parsed.gemma_memory_limit_gb,
    ) == (4, 4, 2, 3, 3, 7.5)

    backend._apply_server_engine_overrides(args())
    assert backend.GEMMA_ENGINE_CONFIG["SALT_GEMMA_PLATFORM_RECIPE"] == "ec2"
    assert backend.validate_gemma_target_route_config(
        backend.GEMMA_ENGINE_CONFIG
    ) == {"configured": True, "n": 32, "x": 32, "f": 1, "q": 4,
          "nodes": 32, "candidate_count": 32}
    assert backend.GEMMA_EXPERT_BUDGET_GB == 6
    assert backend.GEMMA_ENGINE_CONFIG["SALT_GEMMA_MEMORY_LIMIT_GB"] == "14"

    backend._apply_server_engine_overrides(args(4, 4, 2, 3, 3, 7.5))
    assert backend.validate_gemma_target_route_config(
        backend.GEMMA_ENGINE_CONFIG
    ) == {"configured": True, "n": 4, "x": 4, "f": 2, "q": 3,
          "nodes": 8, "candidate_count": 8}
    assert backend.GEMMA_EXPERT_BUDGET_GB == 3
    assert backend.GEMMA_EXPERT_BUDGET_BYTES == 3_000_000_000
    assert backend.GEMMA_ENGINE_CONFIG["SALT_GEMMA_MEMORY_LIMIT_GB"] == "7.5"

    instance = backend.Gemma4Backend(backend.Gemma4Config(
        source_dir=ROOT,
        pool=ROOT / "Makefile",
        receipt=ROOT / "Makefile",
        context_tokens=512,
        max_output_tokens=16,
        prefill_chunk_tokens=512,
        kv_budget_gb=1.0,
    ))
    effective = instance.capabilities()["engine_config"]
    assert effective == {
        "platform_recipe": "ec2",
        "compute_node": "cpu",
        "nfq": {"configured": True, "n": 4, "f": 2, "q": 3,
                "nodes": 8, "candidate_count": 8},
        "mtp_requested": False,
        "target_x": 4,
        "target_kv_warmup_rows": 512,
        "target_warm_x": 4,
        "target_area_workers": 8,
        "expert_budget_gb": 3,
        "memory_limit_gb": 7.5,
        "target_gpu_program": False,
        "target_cpu_graph": False,
    }

    try:
        backend._apply_server_engine_overrides(args(4, 4, None, 3))
    except backend.RequestError as exc:
        assert "requires NFQ N/F/Q and TARGET X" in str(exc)
    else:
        raise AssertionError("incomplete NFQ override was accepted")

    try:
        backend._apply_server_engine_overrides(args(128, 128, 2, 1))
    except backend.RequestError as exc:
        assert "N*F exceeds" in str(exc)
    else:
        raise AssertionError("oversized NFQ override was accepted")

    print("GEMMA4_SERVER_LAUNCH_POLICY_TEST_PASS")


if __name__ == "__main__":
    main()
