# Installation

## Requirements

- a Cambricon MLU card with the **Neuware** toolkit installed (CNRT, CNNL and
  CNCL);
- TensorPlay in the same environment (`pip install tensorplay`);
- a host C++ compiler for the first load.

## Environment

```bash
export NEUWARE_HOME=/usr/local/neuware   # Neuware toolkit install path
export LD_LIBRARY_PATH=$NEUWARE_HOME/lib64:$LD_LIBRARY_PATH
```

## Install

```bash
pip install .            # or: pip install -e .
```

The first `import tensorplay_mlu` compiles the native sources against the
installed Neuware toolkit and caches the result under
`~/.cache/tensorplay_extensions`. Later loads reuse the cache; a toolkit
upgrade changes the cache key and triggers one rebuild.

## Verify

```python
import tensorplay as tp
import tensorplay_mlu

tensorplay_mlu.load()
a = tp.randn(2, 3, device="mlu")
print(a.abs().sum().cpu().item())
```

## Optional: MagicMind

The graph backend needs the extra dependency:

```bash
pip install magicmind
```

Without it the `magicmind` backend is reported as unavailable, and naming it
in `tensorplay.compile` explains what to install. The device backend keeps
working either way.
