# Graph compilation (MagicMind)

`tensorplay.compile(fn, backend="magicmind")` lowers a captured region through
Cambricon **MagicMind** and runs it on the MLU. The region is exported to ONNX,
parsed into a MagicMind network, and built into an MLU model cached under
`~/.cache/tensorplay-magicmind`. The cache key covers the graph, the sample
shapes and dtypes, and the settings, so a rebuild only happens when something
that could change the binary changed.

```python
import tensorplay as tp
import tensorplay_mlu

tensorplay_mlu.load()

def region(x, w, bias):
    return tp.softmax(tp.relu(x @ w + bias), 1)

f = tp.compile(region, backend="magicmind")
x = tp.randn(8, 16, device="mlu")
w = tp.randn(16, 32, device="mlu")
b = tp.randn(32, device="mlu")
print(f(x, w, b).device)          # mlu
```

## Options

Passed through `options=`, or as flat keywords:

| Option | Meaning |
| --- | --- |
| `precision` | `"fp32"` (default) or `"fp16"` |
| `mlu_archs` | architectures the built binary targets, for example `["mtp_372"]`; unset lets the builder choose |
| `cache_dir` | directory for serialized models; `None` disables the disk cache |
| `pass_through_build_failures` | raise on a build failure instead of running the region uncompiled |

## `GraphRuntime` integration (`tensorplay.serve`)

Importing `tensorplay_mlu` registers both `"magicmind"` (higher priority when
the MagicMind SDK is installed) and `"mlu"` (CNNL eager + `MLUGraph` capture
fallback) with `tensorplay.serve.register_serve_backend(...)`. Calling
`tp.serve.GraphRuntime(model, config=tp.serve.GraphRuntimeConfig(backend="auto", device="mlu"))`
selects `"magicmind"` automatically when the SDK is available and degrades
cleanly to `"mlu"` otherwise.

## When it is not available

MagicMind is an optional dependency. Without it the backend is reported as
unavailable, and naming it in `tensorplay.compile` explains what to install. A
region MagicMind cannot build stays on its interpreter, so a coverage gap never
fails the whole compile.
