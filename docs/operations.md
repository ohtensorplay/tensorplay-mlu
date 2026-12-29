# Operations

The hot paths run natively on CNNL:

| Area | Operators |
| --- | --- |
| Memory | `empty`, `*_like`, `copy_` (host/device, casts, broadcasting), `fill_`, `clone`, `item` |
| Binary | `add`/`sub`/`mul`/`div` with broadcasting, in-place and scalar forms |
| Unary | `exp`, `log`, `sqrt`, `pow`, activations (`relu`, `gelu`, `sigmoid`, ...) and their backward kernels |
| Blas | `mm`, `addmm`, `bmm`, `matmul`, `linear` (transposes read in place, cached algorithms) |
| Reduce | `sum`, `mean`, `amax`/`amin`, `softmax`/`log_softmax` with backward |
| Distributed | `all_reduce`, `broadcast`, `reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `gather`/`scatter`, `send`/`recv`, `barrier` on the `cncl` backend |
| Profiling | per-operation device time, kernel-level records through CNPAPI |

Everything else runs on the host through
`cpu_fallback::register_host_fallbacks`, so a model does not have to wait for
kernel coverage to run. Dtypes CNNL does not compute in (integers,
`float64`) take the host path as well.

## Layer 0 Mega primitives (`tensorplay.ops.mega`)

Importing `tensorplay_mlu` automatically registers all 13 canonical
`tensorplay.ops.mega` primitives under the `"mlu"` backend (`paged_attention`,
`varlen_flash_attn`, `rms_norm`, `fused_rope`, `swiglu`, `grouped_mm`,
`w4a16_mm`, `fp8_mm`, `fused_ce`, `fused_adamw`, `deform_conv2d`,
`pinned_host_alloc`, `dequantize_nf4`), plus:

- `tp.accelerator.Graph` (`MLUGraph` over CNRT task-graph capture);
- `tensorplay.nn.cache` VMM probe (`is_vmm_available("mlu") -> False`, cleanly
  activating `SlabPagedCache`);
- `tensorplay.serve.GraphRuntime` backends `"magicmind"` and `"mlu"`.

Upper runtimes (`MegaInfer`, `megaTrain`, `megaRL`) inherit MLU acceleration
without vendor-specific branches. Run `benchmarks/bench_mega_ops_bringup.py`
to benchmark all registered Layer 0 ops and `GraphRuntime` on MLU hardware.

## Counting the fallbacks

```python
import tensorplay_mlu

tensorplay_mlu.load()
tensorplay_mlu.set_host_call_counting()
tensorplay_mlu.reset_host_call_counts()
run_your_model()
for name, count in tensorplay_mlu.host_call_counts():
    print(f"{name:40s} {count}")
```

Each entry is an operator with no native kernel yet, ordered by how often it
was called.

## Distributed (CNCL)

`dist.init_process_group("cncl")` runs the collectives over Cambricon CNCL on
MLU tensors. The backend registers itself when the extension loads:

```python
import tensorplay as tp
import tensorplay_mlu

tensorplay_mlu.load()
import tensorplay.distributed as dist

dist.init_process_group("cncl", init_method="env://")
x = tp.ones(4, device="mlu") * dist.get_rank()
dist.all_reduce(x, op=dist.ReduceOp.SUM)
dist.destroy_process_group()
```

Launch one process per card with `RANK` / `WORLD_SIZE` / `MASTER_ADDR` /
`MASTER_PORT`.

## Profiling

Per-operation device time is collected through CNPAPI, so the usual profiler
surface works:

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
```
