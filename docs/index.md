# tensorplay-mlu

TensorPlay's Cambricon MLU backend: a native, out-of-tree device backend that
fills TensorPlay's `PrivateUse1` slot for Cambricon MLUs through CNRT and the
CNNL operator library.

This manual is also published at <https://www.tensorplay.cn/docs/backends/mlu/>,
beside the core reference.

```python
import tensorplay as tp
import tensorplay_mlu             # compiles the native part on first load

x = tp.randn(64, 64, device="mlu")
y = (x @ x).relu().sum()
print(y.item())
```

## What it provides

- memory from CNRT through a **caching allocator**;
- operators on **CNNL** kernels;
- every operator without an MLU kernel on the **host** through the generic
  fallback, so a model runs end to end from the first day;
- the device spelled `"mlu"` (`tp.ones(3, device="mlu")`).

The native sources ship inside the wheel and are compiled against the
installed Neuware toolkit the first time the backend loads, then cached under
`~/.cache/tensorplay_extensions`.

The same package ships a **MagicMind graph backend**:
`tensorplay.compile(fn, backend="magicmind")` lowers a captured region through
Cambricon MagicMind and runs it on the MLU — see
[Graph compilation](compiler.md).

## Quick start

```python
import tensorplay as tp
import tensorplay_mlu

tensorplay_mlu.load()
tp.manual_seed(0)

x = tp.randn(256, 256, device="mlu")
w = tp.randn(256, 256, device="mlu")

y = x @ w
z = y.relu().softmax(-1)
loss = z.sum()
loss.backward()

print(z.cpu().shape, float(loss.cpu()))
```

## Where to go next

- [Installation](installation.md) — Neuware, environment, verification
- [Operations](operations.md) — what runs on the card, what falls back
- [Graph compilation](compiler.md) — the MagicMind backend
- [Performance](performance.md) — the paired benchmark against `torch_mlu`

Source, issues and releases live at
[ohtensorplay/tensorplay-mlu](https://github.com/ohtensorplay/tensorplay-mlu).
