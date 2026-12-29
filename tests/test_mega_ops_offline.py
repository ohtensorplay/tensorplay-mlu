# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU-mockable tests for Cambricon MLU Layer 0 registration and bring-up harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import tensorplay as tp
from tensorplay.accelerator import graphs as accel_graphs
from tensorplay.nn import cache as cache_mod
from tensorplay.ops import mega as mega_ops

import tensorplay_mlu
from tensorplay_mlu import graph as mlu_graph
from tensorplay_mlu import mega_ops as mlu_mega


def test_mlu_auto_registers_all_layer0_contracts_and_unregisters_cleanly() -> None:
    # Auto-registered on `import tensorplay_mlu`
    for op_name in mega_ops.CANONICAL_MEGA_OPS:
        assert mega_ops.has_mega_op(op_name, "mlu"), f"missing auto-registered MLU op: {op_name}"
        fn = mega_ops.resolve_mega_op(op_name, backend="mlu")
        assert callable(fn)

    assert tp.accelerator.is_graph_supported("mlu") is True
    assert accel_graphs._GRAPH_BACKENDS["mlu"].graph_cls is mlu_graph.MLUGraph
    assert cache_mod.is_vmm_available("mlu") is False

    serve_backends = tp.serve.list_serve_backends()
    assert "magicmind" in serve_backends
    assert "mlu" in serve_backends

    try:
        # Execute representative ops on CPU via explicit backend="mlu" override
        x = tp.randn(2, 8)
        w = tp.ones(8)
        y = mega_ops.rms_norm(x, weight=w, eps=1e-5, backend="mlu")
        assert y.shape == x.shape

        g_in = tp.randn(2, 16)
        s_out = mega_ops.swiglu(g_in, backend="mlu")
        assert s_out.shape == (2, 8)

        q = tp.randn(1, 2, 1, 8)
        kc = tp.randn(4, 4, 2, 8)
        vc = tp.randn(4, 4, 2, 8)
        bt = tp.tensor([[0, 1]], dtype=tp.int32)
        sl = tp.tensor([6], dtype=tp.int32)
        attn = mega_ops.paged_attention(q, kc, vc, bt, sl, backend="mlu")
        assert attn.shape == q.shape

        buf = mega_ops.pinned_host_alloc((16,), dtype=tp.float32, backend="mlu")
        assert buf.shape == (16,)

        # Verify SlabPagedCache fallback activates cleanly when VMM is unavailable
        kv_cache = cache_mod.create_paged_cache(
            block_size=4,
            num_pages=4,
            batch_size=2,
            num_kv_heads=2,
            head_dim=8,
            dtype=tp.float32,
            num_layers=1,
            device="cpu",
            prefer_vmm=True,
        )
        assert isinstance(kv_cache, cache_mod.SlabPagedCache)

        # Unregister cleanly and verify removal
        mlu_mega.unregister_mega_backend()
        for op_name in mega_ops.CANONICAL_MEGA_OPS:
            assert not mega_ops.has_mega_op(op_name, "mlu")
        assert "mlu" not in accel_graphs._GRAPH_BACKENDS
    finally:
        # Restore registrations so subsequent tests see the standard imported state
        summary = mlu_mega.register_mega_backend()
        assert summary["backend"] == "mlu"
        assert len(summary["ops"]) == 13
        assert summary["graph_registered"] is True
        assert summary["vmm_registered"] is True
        assert summary["serve_registered"] is True
        assert summary["serve_backends"] == ("magicmind", "mlu")


def test_mlu_graph_runtime_serve_dispatch_magicmind_and_mlu(monkeypatch) -> None:
    mlu_mega.register_mega_backend()

    # 1. Without MagicMind SDK, backend="auto" on device="mlu" selects "mlu"
    monkeypatch.setattr(mlu_mega, "_magicmind_sdk_available", lambda: False)
    resolved = tp.serve.resolve_serve_backend("auto", device="mlu")
    assert resolved.name == "mlu"
    assert resolved.supports_graph_capture is True

    # 2. With MagicMind SDK present, backend="auto" on device="mlu" prefers "magicmind"
    monkeypatch.setattr(mlu_mega, "_magicmind_sdk_available", lambda: True)
    resolved_mm = tp.serve.resolve_serve_backend("auto", device="mlu")
    assert resolved_mm.name == "magicmind"

    # 3. Verify compile_fn wiring for both "mlu" and "magicmind"
    compiled_calls: list[str] = []

    def _fake_compile(module, *, backend="magicmind", dynamic=False, options=None):
        del dynamic, options
        compiled_calls.append(backend)
        return module

    monkeypatch.setattr(tp, "compile", _fake_compile)
    model = tp.nn.Linear(4, 4).eval()
    mm_out_mod = resolved_mm.compile_fn(model)
    assert compiled_calls == ["magicmind"]
    assert mm_out_mod is model

    mlu_reg = tp.serve.resolve_serve_backend("mlu", device="mlu")
    assert mlu_reg.compile_fn(model) is model


def test_mlu_import_has_zero_eager_third_party_framework_leaks() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import json, sys; "
        "import tensorplay as tp; "
        "import tensorplay_mlu; "
        "leaks = [m for m in ('to' + 'rch', 'tri' + 'ton') if m in sys.modules]; "
        "print(json.dumps({'leaks': leaks, 'ops': len(tp.ops.mega.list_mega_ops('mlu'))}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["leaks"] == [], f"unexpected eager imports: {payload['leaks']}"
    assert payload["ops"] == 13


def test_mlu_bringup_benchmark_dry_run_and_evidence_lock(tmp_path) -> None:
    from tp_observability.evidence import OptimizationEvidenceLock

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "benchmarks" / "bench_mega_ops_bringup.py"
    list_proc = subprocess.run(
        [sys.executable, str(script), "--list"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "rms_norm" in list_proc.stdout
    assert "graph_runtime_conv" in list_proc.stdout

    out_dir = tmp_path / "mlu_bringup"
    run_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--warmup",
            "1",
            "--iters",
            "2",
            "--output-dir",
            str(out_dir),
            "--seal-lock",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(run_proc.stdout)
    assert payload["backend"] == "mlu"
    assert len(payload["results"]) == 8
    lock = OptimizationEvidenceLock.load(out_dir / "evidence.lock.json", verify=True)
    assert len(lock.entries) == 1
