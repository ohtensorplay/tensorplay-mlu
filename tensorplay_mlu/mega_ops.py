# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Layer 0 ``tensorplay.ops.mega``, ``tp.accelerator.Graph``, VMM, and serve registration for Cambricon MLU.

Binds Cambricon MLU CNNL primitives (with portable fallback where an explicit
CNNL fused op is not yet present), ``MLUGraph`` (CNRT task-graph capture),
non-throwing VMM probe (cleanly activating ``SlabPagedCache``), and
``tensorplay.serve`` backends (``"magicmind"`` and ``"mlu"``) into TensorPlay's
Layer 0 registries so every Mega runtime inherits MLU acceleration without
vendor-specific branches in Layer 1.
"""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

__all__ = [
    "MLU_MEGA_OPS",
    "register_graph_backend",
    "register_mega_backend",
    "register_mega_ops",
    "register_serve_backend",
    "register_vmm_backend",
    "unregister_mega_backend",
]

MLU_MEGA_OPS: tuple[str, ...] = (
    "paged_attention",
    "varlen_flash_attn",
    "rms_norm",
    "fused_rope",
    "swiglu",
    "grouped_mm",
    "w4a16_mm",
    "fp8_mm",
    "fused_ce",
    "fused_adamw",
    "deform_conv2d",
    "pinned_host_alloc",
    "dequantize_nf4",
)


def _mlu_rms_norm(
    x: tp.Tensor,
    weight: tp.Tensor | None = None,
    eps: float = 1e-6,
    *,
    normalized_shape: tuple[int, ...] | None = None,
) -> tp.Tensor:
    shape = normalized_shape if normalized_shape is not None else (int(x.shape[-1]),)
    rms_fn = getattr(tp, "rms_norm", None)
    if callable(rms_fn):
        try:
            return rms_fn(x, shape, weight=weight, eps=eps)
        except Exception:
            pass
    from tensorplay.ops.mega import _default_rms_norm

    return _default_rms_norm(
        x,
        weight=weight,
        eps=eps,
        normalized_shape=normalized_shape,
    )


def _mlu_fused_rope(
    query: tp.Tensor,
    key: tp.Tensor,
    cos: tp.Tensor,
    sin: tp.Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
) -> tuple[tp.Tensor, tp.Tensor]:
    rope_fn = getattr(tp, "fused_rope", None)
    if not interleaved and callable(rope_fn) and query.device.type == "mlu":
        try:
            return rope_fn(query, key, cos, sin, position_offset)
        except Exception:
            pass
    from tensorplay.ops.mega import _default_fused_rope

    return _default_fused_rope(
        query,
        key,
        cos,
        sin,
        position_offset=position_offset,
        interleaved=interleaved,
    )


def _mlu_swiglu(x_or_gate: tp.Tensor, up: tp.Tensor | None = None) -> tp.Tensor:
    tp_ops = getattr(tp.ops, "tp", None)
    if up is None:
        silu_and_mul = getattr(tp_ops, "silu_and_mul", None) if tp_ops is not None else None
        if callable(silu_and_mul) and x_or_gate.device.type == "mlu":
            try:
                return silu_and_mul(x_or_gate)
            except Exception:
                pass
        gate, up_part = x_or_gate.chunk(2, dim=-1)
        return F.silu(gate) * up_part
    silu_mul = getattr(tp_ops, "silu_mul", None) if tp_ops is not None else None
    if callable(silu_mul) and x_or_gate.device.type == "mlu":
        try:
            return silu_mul(x_or_gate, up)
        except Exception:
            pass
    return F.silu(x_or_gate) * up


def _mlu_grouped_mm(
    input: tp.Tensor,
    mat2: tp.Tensor,
    offs: tp.Tensor | None = None,
) -> tp.Tensor:
    grouped_fn = getattr(tp, "grouped_mm", None)
    if offs is not None and callable(grouped_fn) and input.device.type == "mlu":
        try:
            return grouped_fn(input, mat2, offs)
        except Exception:
            pass
    from tensorplay.ops.mega import _default_grouped_mm

    return _default_grouped_mm(input, mat2, offs)


def _mlu_paged_attention(
    query: tp.Tensor,
    key_cache: tp.Tensor,
    value_cache: tp.Tensor,
    block_table: tp.Tensor,
    seqused_k: tp.Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> tp.Tensor:
    """Gather paged KV slots and dispatch through CNNL-accelerated SDPA."""
    squeeze_q = query.dim() == 3
    q4 = query.unsqueeze(2) if squeeze_q else query
    batch, num_heads, q_len, head_dim = q4.shape
    block_size = int(key_cache.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    v_dim = int(value_cache.shape[3])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    if softcap != 0.0 or window_size != (-1, -1) or head_dim != v_dim:
        from tensorplay.ops.mega import _default_paged_attention

        return _default_paged_attention(
            query,
            key_cache,
            value_cache,
            block_table,
            seqused_k,
            scale=scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
        )

    flat_k = key_cache.reshape(-1, num_kv_heads, head_dim)
    flat_v = value_cache.reshape(-1, num_kv_heads, v_dim)
    seq_lens = [int(seqused_k[b].item()) for b in range(batch)]
    repeat_factor = num_heads // num_kv_heads if num_heads % num_kv_heads == 0 else 1
    outputs: list[tp.Tensor] = []

    for b in range(batch):
        kv_len = seq_lens[b]
        if kv_len <= 0:
            outputs.append(
                tp.zeros((1, num_heads, q_len, v_dim), dtype=q4.dtype, device=q4.device)
            )
            continue
        n_blocks = (kv_len + block_size - 1) // block_size
        blocks = block_table[b, :n_blocks].long()
        offsets = tp.arange(block_size, device=q4.device, dtype=tp.int64)
        slots = (blocks.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)[:kv_len]
        kb = flat_k[slots].transpose(0, 1).unsqueeze(0)
        vb = flat_v[slots].transpose(0, 1).unsqueeze(0)
        if repeat_factor > 1:
            kb = kb.repeat_interleave(repeat_factor, dim=1)
            vb = vb.repeat_interleave(repeat_factor, dim=1)
        qb = q4[b : b + 1]
        use_causal = bool(causal and q_len > 1 and q_len == kv_len)
        ob = F.scaled_dot_product_attention(
            qb, kb, vb, scale=attn_scale, is_causal=use_causal
        )
        outputs.append(ob.to(q4.dtype))

    result = tp.cat(outputs, dim=0)
    return result.squeeze(2) if squeeze_q else result


def _mlu_varlen_flash_attn(
    query: tp.Tensor,
    key: tp.Tensor,
    value: tp.Tensor,
    cu_seqlens_q: tp.Tensor,
    cu_seqlens_k: tp.Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    enable_gqa: bool = False,
    seqused_k: tp.Tensor | None = None,
    block_table: tp.Tensor | None = None,
    return_aux: Any = None,
) -> Any:
    from tensorplay.ops.mega import _default_varlen_flash_attn

    return _default_varlen_flash_attn(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        enable_gqa=enable_gqa,
        seqused_k=seqused_k,
        block_table=block_table,
        return_aux=return_aux,
    )


def _mlu_w4a16_mm(
    x: tp.Tensor,
    qweight: tp.Tensor,
    scales: tp.Tensor,
    zeros: tp.Tensor | None = None,
    *,
    group_size: int = 128,
    bias: tp.Tensor | None = None,
    out_dtype: Any = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_w4a16_mm

    return _default_w4a16_mm(
        x,
        qweight,
        scales,
        zeros=zeros,
        group_size=group_size,
        bias=bias,
        out_dtype=out_dtype,
    )


def _mlu_fp8_mm(
    x: tp.Tensor,
    weight: tp.Tensor,
    scale_a: tp.Tensor,
    scale_b: tp.Tensor,
    *,
    bias: tp.Tensor | None = None,
    out_dtype: Any = None,
    use_fast_accum: bool = False,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_fp8_mm

    return _default_fp8_mm(
        x,
        weight,
        scale_a,
        scale_b,
        bias=bias,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )


def _mlu_fused_ce(
    input_or_logits: tp.Tensor,
    target: tp.Tensor,
    *,
    linear_weight: tp.Tensor | None = None,
    linear_bias: tp.Tensor | None = None,
    weight: tp.Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_fused_ce

    return _default_fused_ce(
        input_or_logits,
        target,
        linear_weight=linear_weight,
        linear_bias=linear_bias,
        weight=weight,
        reduction=reduction,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def _mlu_fused_adamw(
    params: list[tp.Tensor],
    grads: list[tp.Tensor],
    exp_avgs: list[tp.Tensor],
    exp_avg_sqs: list[tp.Tensor],
    state_steps: list[tp.Tensor],
    *,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
    amsgrad: bool = False,
    max_exp_avg_sqs: list[tp.Tensor] | None = None,
    maximize: bool = False,
    grad_scale: tp.Tensor | None = None,
    found_inf: tp.Tensor | None = None,
) -> None:
    if not params:
        return
    max_list = max_exp_avg_sqs if max_exp_avg_sqs is not None else []
    fused_fn = getattr(tp, "_fused_adamw_", None)
    if callable(fused_fn) and params[0].device.type == "mlu":
        try:
            fused_fn(
                params,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_list,
                state_steps,
                float(lr),
                float(beta1),
                float(beta2),
                float(weight_decay),
                float(eps),
                bool(amsgrad),
                bool(maximize),
                grad_scale,
                found_inf,
            )
            return
        except Exception:
            pass
    from tensorplay.ops.mega import _default_fused_adamw

    _default_fused_adamw(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        state_steps,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        amsgrad=amsgrad,
        max_exp_avg_sqs=max_exp_avg_sqs,
        maximize=maximize,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )


def _mlu_deform_conv2d(
    input: tp.Tensor,
    offset: tp.Tensor,
    weight: tp.Tensor,
    bias: tp.Tensor | None = None,
    stride: tuple[int, int] | int = (1, 1),
    padding: tuple[int, int] | int = (0, 0),
    dilation: tuple[int, int] | int = (1, 1),
    mask: tp.Tensor | None = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_deform_conv2d

    return _default_deform_conv2d(
        input,
        offset,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        mask=mask,
    )


def _mlu_pinned_host_alloc(
    shape_or_numel: int | tuple[int, ...] | list[int],
    dtype: Any = None,
    *,
    require_pinned: bool = False,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_pinned_host_alloc

    return _default_pinned_host_alloc(
        shape_or_numel,
        dtype=dtype,
        require_pinned=require_pinned,
    )


def _mlu_dequantize_nf4(
    state: dict[str, Any],
    *,
    dtype: Any | None = None,
    codebook: tp.Tensor | None = None,
) -> tp.Tensor:
    from tensorplay.ops.mega import _default_dequantize_nf4

    return _default_dequantize_nf4(state, dtype=dtype, codebook=codebook)


_OP_TABLE: dict[str, Any] = {
    "paged_attention": _mlu_paged_attention,
    "varlen_flash_attn": _mlu_varlen_flash_attn,
    "rms_norm": _mlu_rms_norm,
    "fused_rope": _mlu_fused_rope,
    "swiglu": _mlu_swiglu,
    "grouped_mm": _mlu_grouped_mm,
    "w4a16_mm": _mlu_w4a16_mm,
    "fp8_mm": _mlu_fp8_mm,
    "fused_ce": _mlu_fused_ce,
    "fused_adamw": _mlu_fused_adamw,
    "deform_conv2d": _mlu_deform_conv2d,
    "pinned_host_alloc": _mlu_pinned_host_alloc,
    "dequantize_nf4": _mlu_dequantize_nf4,
}


def _probe_mlu_vmm(_device: Any = None) -> bool:
    """Non-throwing CNRT VMM probe.

    Returns ``False`` when CNRT virtual memory reservation is unavailable or the
    native library is not loaded so ``tensorplay.nn.cache`` activates
    ``SlabPagedCache`` cleanly.
    """
    try:
        from . import _LIB, is_loaded

        if not is_loaded() or _LIB is None:
            return False
        probe_fn = getattr(_LIB, "tp_mlu_is_vmm_supported", None)
        if probe_fn is None:
            return False
        return bool(probe_fn())
    except Exception:
        return False


def _magicmind_sdk_available() -> bool:
    try:
        return importlib.util.find_spec("magicmind") is not None
    except Exception:
        return False


def _compile_magicmind_serve(
    module: Any,
    *,
    dynamic: bool = False,
    options: dict[str, Any] | None = None,
) -> Any:
    opts = dict(options) if options else {}
    return tp.compile(module, backend="magicmind", dynamic=dynamic, options=opts or None)


def _magicmind_serve_available(dev_type: str) -> bool:
    return dev_type == "mlu" and _magicmind_sdk_available()


def _compile_mlu_serve(
    module: Any,
    *,
    dynamic: bool = False,
    options: dict[str, Any] | None = None,
) -> Any:
    del dynamic, options
    return module


def _mlu_serve_available(dev_type: str) -> bool:
    return dev_type == "mlu"


def register_mega_ops(*, priority: int = 10) -> tuple[str, ...]:
    """Register all 13 canonical Cambricon MLU primitives with ``tensorplay.ops.mega``."""
    from tensorplay.ops.mega import register_mega_op

    registered: list[str] = []
    for name, fn in _OP_TABLE.items():
        register_mega_op(name, "mlu", fn, priority=priority, overwrite=True)
        registered.append(name)
    return tuple(registered)


def register_graph_backend() -> bool:
    """Register ``MLUGraph`` (CNRT task-graph capture) with ``tensorplay.accelerator``."""
    register_fn = getattr(tp.accelerator, "register_graph_backend", None)
    if not callable(register_fn):
        return False
    from . import graph as mlu_graph

    register_fn(
        "mlu",
        mlu_graph.MLUGraph,
        pool_handle_fn=mlu_graph.graph_pool_handle,
        is_capturing_fn=mlu_graph.is_current_stream_capturing,
        context_fn=mlu_graph.graph,
    )
    return True


def register_vmm_backend() -> bool:
    """Register the non-throwing MLU VMM probe with ``tensorplay.nn.cache``."""
    from tensorplay.nn import cache as _cache_mod

    register_fn = getattr(_cache_mod, "register_vmm_backend", None)
    if not callable(register_fn):
        return False
    register_fn("mlu", _probe_mlu_vmm)
    return True


def register_serve_backend(*, priority: int = 50) -> bool:
    """Register ``"magicmind"`` and ``"mlu"`` backends with ``tensorplay.serve``."""
    try:
        from tensorplay import serve as _serve_mod
    except Exception:
        return False
    reg_fn = getattr(_serve_mod, "register_serve_backend", None)
    if not callable(reg_fn):
        try:
            from tensorplay.serve import backends as _serve_backends
        except Exception:
            return False
        reg_fn = getattr(_serve_backends, "register_serve_backend", None)
    if not callable(reg_fn):
        return False

    reg_fn(
        "magicmind",
        compile_fn=_compile_magicmind_serve,
        is_available_fn=_magicmind_serve_available,
        priority=priority,
        device_types=("mlu",),
        supports_graph_capture=False,
    )
    reg_fn(
        "mlu",
        compile_fn=_compile_mlu_serve,
        is_available_fn=_mlu_serve_available,
        priority=max(1, priority - 10),
        device_types=("mlu",),
        supports_graph_capture=True,
    )
    return True


def register_mega_backend(*, priority: int = 10) -> dict[str, Any]:
    """Register MLU ops, ``MLUGraph``, VMM probe, and ``GraphRuntime`` backends."""
    ops = register_mega_ops(priority=priority)
    graph_ok = register_graph_backend()
    vmm_ok = register_vmm_backend()
    serve_ok = register_serve_backend()
    return {
        "backend": "mlu",
        "ops": ops,
        "graph_registered": graph_ok,
        "vmm_registered": vmm_ok,
        "serve_registered": serve_ok,
        "serve_backends": ("magicmind", "mlu") if serve_ok else (),
    }


def unregister_mega_backend() -> None:
    """Remove Cambricon MLU registrations from Layer 0 registries."""
    from tensorplay.ops.mega import unregister_mega_op

    for name in _OP_TABLE:
        unregister_mega_op(name, "mlu")
    unreg_graph = getattr(tp.accelerator, "unregister_graph_backend", None)
    if callable(unreg_graph):
        unreg_graph("mlu")
    from tensorplay.nn import cache as _cache_mod

    unreg_vmm = getattr(_cache_mod, "unregister_vmm_backend", None)
    if callable(unreg_vmm):
        unreg_vmm("mlu")
    try:
        from tensorplay import serve as _serve_mod

        unreg_serve = getattr(_serve_mod, "unregister_serve_backend", None)
        if callable(unreg_serve):
            unreg_serve("mlu")
            unreg_serve("magicmind")
    except Exception:
        pass
