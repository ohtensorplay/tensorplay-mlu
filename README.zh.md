<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/cambricon-lockup-white.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/cambricon-lockup.png">
    <img src="docs/images/cambricon-lockup.png" alt="Cambricon" width="420">
  </picture>
</p>

<h1 align="center">tensorplay-mlu</h1>

**[TensorPlay](https://github.com/bluemoon-o2/TensorPlay) 的寒武纪 MLU 原生加速后端** —— 隶属
[TensorPlay Mega](https://www.tensorplay.cn/zh-CN/) 开放全栈（轻装上阵，直抵前沿），通过
CNRT 驱动与 CNNL 内核库让 TensorPlay 流畅运行在寒武纪 MLU 加速卡上。

```python
import tensorplay as tp
import tensorplay_mlu            # 首次加载时编译原生部分

x = tp.randn(64, 64, device="mlu")
y = (x @ x).relu().sum()
print(y.item())
```

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![TensorPlay](https://img.shields.io/badge/powered%20by-TensorPlay-orange)](https://github.com/bluemoon-o2/TensorPlay)

<p align="center">
  <a href="./README.md">English</a> ·
  <a href="./README.zh.md"><strong>中文</strong></a> ·
  <a href="https://www.tensorplay.cn/docs/backends/mlu/">后端手册</a> ·
  <a href="https://www.tensorplay.cn/zh-CN/">官网</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

---

## 简介

TensorPlay 为框架之外的加速器预留了一个设备槽位（`PrivateUse1`）。本包为寒武纪
MLU 填充该槽位：

- 内存来自 CNRT，通过**缓存分配器**管理；
- 算子运行在 **CNNL** 内核上；
- 尚未提供 MLU 内核的算子会通过通用 fallback 在**主机**上运行，因此模型从一开始
  就能端到端跑通；
- 在 TensorPlay 中设备名写作 `"mlu"`（`tp.ones(3, device="mlu")`）。

原生源码随 wheel 一起分发，首次加载时针对已安装的 Neuware 工具链编译，并缓存在
`~/.cache/tensorplay_extensions` 下。

同一个包还带有 **MagicMind 图后端**（`tensorplay.compile(fn, backend="magicmind")`），
并在导入时自动注册 TensorPlay **Layer 0 Mega 契约**（`tensorplay_mlu.mega_ops`）：

- 全部 13 个规范 `tensorplay.ops.mega` 原语（CNNL 原生路径 + 可移植回退，零冗余框架提前导入）；
- `tp.accelerator.Graph`（基于 CNRT 任务图捕获的 `MLUGraph`）；
- 无异常 `tensorplay.nn.cache` VMM 探测（未开启 VMM 时平稳回退 `SlabPagedCache`）；
- `tensorplay.serve.GraphRuntime` 后端（`"magicmind"` 与 `"mlu"`），供 `MegaInfer`、
  `megaTrain`、`megaRL` 自动协商调用。

详见 [图编译（MagicMind）](#图编译magicmind) 与 `benchmarks/bench_mega_ops_bringup.py`。

## 安装

### 依赖

- 一块寒武纪 MLU 卡，并安装 **Neuware 工具链**（`CNToolkit`、`CNNL` 等，安装方法见
  寒武纪官方用户手册）；
- 在同一环境中安装 TensorPlay（`pip install tensorplay`）；
- **MagicMind** SDK，仅 `magicmind` 图后端需要。

### 环境变量

```bash
export NEUWARE_HOME=/usr/local/neuware   # Neuware 工具链安装路径
export LD_LIBRARY_PATH=$NEUWARE_HOME/lib64:$LD_LIBRARY_PATH
```

### 安装本包

```bash
git clone https://github.com/ohtensorplay/tensorplay-mlu.git
cd tensorplay-mlu
pip install .            # 或: pip install -e .
```

当 `$NEUWARE_HOME`（默认 `/usr/local/neuware`）存在工具链时，`import tensorplay`
会通过 `tensorplay.backends` 入口点自动加载本后端。也可以显式加载：

```python
import tensorplay_mlu
tensorplay_mlu.load()
```

### 验证安装

```python
import tensorplay as tp
import tensorplay_mlu

tensorplay_mlu.load()
a = tp.randn(2, 3, device="mlu")
print((a.abs().sum()).cpu().item())   # 需要在 MLU 服务器上运行
```

## 快速开始

```python
import tensorplay as tp
import tensorplay_mlu

tensorplay_mlu.load()
tp.manual_seed(0)

x = tp.randn(256, 256, device="mlu")
w = tp.randn(256, 256, device="mlu")

y = x @ w                # 原生 CNNL 矩阵乘
z = y.relu().softmax(-1) # 激活与归约
loss = z.sum()
loss.backward()          # autograd 在后端上正常工作

print(z.cpu().shape, float(loss.cpu()))
```

## 支持的算子

后端在 CNNL 上原生实现以下热路径：

| 类别 | 算子 |
| --- | --- |
| 内存 | `empty`、`*_like`、`copy_`（主机/设备、类型转换、广播）、`fill_`、`clone`、`item` |
| 二元 | `add`/`sub`/`mul`/`div`（广播、原地、标量形式） |
| 一元 | `exp`、`log`、`sqrt`、`pow`、激活（`relu`、`gelu`、`sigmoid` 等）及其反向内核 |
| Blas | `mm`、`addmm`、`bmm`、`matmul`、`linear`（原地读转置、算法缓存） |
| 归约 | `sum`、`mean`、`amax`/`amin`、`softmax`/`log_softmax` 及反向 |
| 分布式 | 在 `cncl` 后端上的 `all_reduce`、`broadcast`、`reduce`、`all_gather`、`reduce_scatter`、`all_to_all`、`gather`/`scatter`、`send`/`recv`、`barrier` |
| 性能剖析 | 逐算子设备时间、通过 CNPAPI 的内核级记录 |

其余算子通过 `cpu_fallback::register_host_fallbacks` 在主机上运行，因此
**任何模型都能跑通**；CNNL 不支持的数据类型（整数、`float64`）同样走主机路径。

## 分布式（CNCL）

`dist.init_process_group("cncl")` 选择在 MLU 张量上经由寒武纪 **CNCL** 执行集合
通信的进程组。该后端在扩展加载时自行注册，无需额外 import 或环境变量：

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

每个卡起一个进程（`torchrun` 风格的 `RANK` / `WORLD_SIZE` / `MASTER_ADDR` /
`MASTER_PORT`），或使用 `tp.distributed.run`。`AVG` 由 `SUM` 加一次缩放实现，
`PRODUCT` 归约遵循 CNCL 的约定。`monitored_barrier` 与任意源接收不可用，会直接
报错。

## 图编译（MagicMind）

`tensorplay.compile(fn, backend="magicmind")` 将被捕获的区域经由寒武纪
**MagicMind** 下沉，并在 MLU 上执行。该区域会导出为 ONNX，解析为 MagicMind
网络，再构建为 MLU 模型，缓存在 `~/.cache/tensorplay-magicmind` 下。缓存键覆盖
图结构、样本形状与数据类型以及各项设置，因此只有当可能改变二进制产物的因素发生
变化时才会重新构建。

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

选项通过 `options=` 传入（也可直接作为关键字参数）：

| 选项 | 含义 |
| --- | --- |
| `precision` | `"fp32"`（默认）或 `"fp16"` |
| `mlu_archs` | 构建产物针对的架构，例如 `["mtp_372"]`；不设置则由构建器决定 |
| `cache_dir` | 序列化模型所在目录；`None` 关闭磁盘缓存 |
| `pass_through_build_failures` | 构建失败时直接报错，而不是让该区域不编译地运行 |

MagicMind 是可选依赖。未安装时该后端会被标记为不可用，在 `tensorplay.compile`
中指名它时会提示需要安装的内容。MagicMind 无法构建的区域会退回其解释器执行，
因此覆盖率缺口不会让整次编译失败。

## 性能

TensorPlay 仓库中的 `benchmark/bench_mlu_vs_torch.py` 在同一张卡上，以每个框架
独立进程、完全相同的负载，将本后端与 `torch + torch_mlu` 对比。下图给出在一张
寒武纪 MLU 卡（MLU590 系列，两侧均开启 TF32，50 次计时取中位数）上的比率；
小于 1.00 表示 TensorPlay 更快：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/benchmark-ratio-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/benchmark-ratio.png">
    <img src="docs/images/benchmark-ratio.png" alt="tensorplay-mlu 与 torch_mlu 基准对比" width="720">
  </picture>
</p>

代表性数据：

| 用例 | torch ms | tensorplay ms | tp/torch |
| --- | ---: | ---: | ---: |
| mm 4096 fp32 | 1.72 | 1.71 | 0.99 |
| mm 1024 fp32 | 0.07 | 0.07 | 0.91 |
| add 4096² fp32 | 0.38 | 0.38 | 1.00 |
| relu 4096² fp32 | 0.15 | 0.14 | 0.97 |
| gelu 4096² fp32 | 0.21 | 0.20 | 0.96 |
| softmax 4096² fp32 | 0.21 | 0.20 | 0.97 |
| sum_all 4096² fp32 | 0.10 | 0.08 | 0.88 |
| bmm 32×512×64×512 fp32 | 0.07 | 0.07 | 1.00 |
| h2d 64 MiB | 5.10 | 5.03 | 0.99 |
| d2h 64 MiB | 26.7 | 5.6 | 0.21 |
| mlp train step fp32 | 0.82 | 0.50 | 0.60 |

逐元素、归约和内存算子与 `torch_mlu` 相当或更快；主机→设备拷贝与其持平，
而**设备→主机拷贝大约快 5 倍**。完整结果可复现：

```bash
cd <tensorplay仓库>
BENCH_FP32_PRECISION=high python benchmark/bench_mlu_vs_torch.py --per-case
```

> **关于 TF32 的说明。** `torch_mlu` 的 float32 矩阵乘始终以 TF32 运行——其
> `allow_tf32` setter 在发行版中是 no-op。基准默认在两侧都开启 TF32
> （`BENCH_FP32_PRECISION=high`）以做同精度对比；设置为
> `BENCH_FP32_PRECISION=highest` 可强制 TensorPlay 一侧使用全精度 float32。

### 分布式加速比

`benchmark/bench_mlu_distributed.py`（位于 TensorPlay 仓库）跑一个数据并行训练步
（1024→4096→1024 的 MLP，梯度用 `all_reduce` 求平均），并报告随卡数增加的吞吐。
下表用两张 MLU 卡、每卡一个进程，走主机网络互联（无 InfiniBand），
在同样每卡 batch 下对比单卡与双卡：

| 每卡 batch | 卡数 | 单步 ms | samples/s | 加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 1.11 | 463k | — |
| 512 | 2 | 12.3 | 83k | 0.18× |
| 4096 | 1 | 5.48 | 748k | — |
| 4096 | 2 | 16.6 | 492k | 0.66× |
| 16384 | 1 | 20.9 | 783k | — |
| 16384 | 2 | 32.1 | 1.02M | 1.30× |

分水岭由梯度交换决定：该 MLP 约 840 万参数，因此每步要 all_reduce 约 33 MB，
在这条互联上无论 batch 多大都约需 10 ms。每卡样本数在几千以下时交换占主导，
加卡只会更慢；每卡约 16k 样本起单步重新变成计算受限，双卡达到 1.30×
（理想 2× 的 65%）。更快的互联会把分水岭推向更小的 batch。单卡吞吐在 batch
超过约 16k 后饱和于 0.78M samples/s。

用每卡一个进程复现：

```bash
RANK=0 WORLD_SIZE=2 MASTER_ADDR=<rank-0主机> MASTER_PORT=<空闲端口> \
  python benchmark/bench_mlu_distributed.py --global-batch 32768 --json out.json
```

## 通用产品名问题

CNNL 会根据驱动上报的产品名选择内核与分块参数。虚拟化或改名的卡可能上报通用名
（`mlu`；CNNL 日志会报 "device name too short"），此时 CNNL 会回退到
unknown-device 配置，其内核会打崩队列或在无错误状态下返回错误数据：2 到 256 行
或单边超过 2048 的矩阵乘、沿最后一轴的长归约、超过 65536 个元素的整张归约、
超过 32 MiB 的半精度逐元素算子，以及所有 bfloat16 算子都会被拒绝。

`DeviceName.cpp` 在驱动之前导出 `cnDeviceGetName`。CNNL 能识别的名字
（`MLU` 加数字）会原样通过；其他名字会被替换为芯片计算能力对应的系列名
（5.x 用 `MLU590`，3.x 用 `MLU370`）。设置 `TP_MLU_DEVICE_NAME` 可强制指定名字。
只有在同一进程中本库先于其他链接驱动的库（例如其他框架的 MLU 集成）加载，
替换才会生效。

## 性能剖析

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
```

每个算子都会得到其 MLU 时间（设备队列上的 notifier），当 `libcnpapi.so` 可加载时，
还会得到其启动的内核、拷贝与填充记录（`prof.kineto_results()`、导出 trace）。
`profile(use_device="mlu")` 请求同样的能力。`tensorplay.utils.count_host_fallbacks()`
会列出仍在主机上运行的算子。

## 仓库布局

| 路径 | 作用 |
| --- | --- |
| `tensorplay_mlu/csrc/MLURuntime.*` | 错误处理、当前设备、每设备队列、每线程 CNNL handle |
| `tensorplay_mlu/csrc/MLUAllocator.*` | 基于 `cnrtMalloc` 的缓存分配器、内存统计 |
| `tensorplay_mlu/csrc/MLUHooks.cpp` | 设备数量、同步、字节拷贝、内存信息 |
| `tensorplay_mlu/csrc/Cnnl.*` | 张量描述符、workspace、稠密/跨步拷贝、dtype 规则 |
| `tensorplay_mlu/csrc/DeviceName.cpp` | 内核库按之选择内核的产品名 |
| `tensorplay_mlu/csrc/CopyKernels.cpp` | `empty`、`*_like` 工厂、`copy_`、`fill_`、`clone` |
| `tensorplay_mlu/csrc/BinaryKernels.cpp` | 带广播的 add/sub/mul/div、原地与标量形式 |
| `tensorplay_mlu/csrc/UnaryKernels.cpp` | exp/log/sqrt/...、`pow`、激活及其反向内核 |
| `tensorplay_mlu/csrc/BlasKernels.cpp` | `mm`、`addmm`、`bmm`、`matmul`、`linear` |
| `tensorplay_mlu/csrc/ReduceKernels.cpp` | `sum`、`mean`、`amax`/`amin`、softmax/log-softmax 及反向 |
| `tensorplay_mlu/csrc/ConvKernels.cpp` | 卷积（1D/2D/3D、转置、膨胀、分组）及反向 |
| `tensorplay_mlu/csrc/PoolKernels.cpp` | 最大/平均池化（1D/2D/3D）与自适应变体及反向 |
| `tensorplay_mlu/csrc/BatchNormKernels.cpp` | 训练与推理下的批归一化 |
| `tensorplay_mlu/csrc/IndexKernels.cpp` | 索引、scatter、gather、scan 与 `where` |
| `tensorplay_mlu/csrc/Cncl.cpp` | 面向 MLU 设备指针的 CNCL 集合通信入口 |
| `tensorplay_mlu/distributed.py` | 驱动上述入口的 `cncl` 进程组 |
| `tensorplay_mlu/csrc/MLUProfiler.cpp` | 剖析器设备时间：每个算子前后一对 notifier |
| `tensorplay_mlu/csrc/MLUActivity.cpp` | 通过 CNPAPI 的剖析器内核级记录 |
| `tensorplay_mlu/csrc/Module.cpp` | C 入口点：主机 fallback、内存统计 |
| `tensorplay_mlu/csrc/NNKernels.cpp` | 神经网络内核：layer norm、dropout、embedding、NLL loss（前向/反向） |
| `tensorplay_mlu/mega_ops.py` | Layer 0 `tensorplay.ops.mega`（13 个规范算子）、`MLUGraph`、VMM 探测与 `tensorplay.serve`（`"magicmind"` / `"mlu"`）注册 |
| `tensorplay_mlu/graph.py` | `MLUGraph` / `Graph` CNRT 任务图捕获与回放 |
| `tensorplay_mlu/compiler/` | MagicMind 图后端：ONNX 下沉、内容寻址的模型缓存、MLU 执行 |
| `benchmarks/bench_mega_ops_bringup.py` | 可复现 MLU590 上机基准与 `tp_observability` 证据锁生成脚本 |
| `tests/` | 离线 Layer 0 契约单测（`test_mega_ops_offline.py`）与硬件内核/MagicMind/CNCL 测试 |

## 版本与配套关系

`tensorplay-mlu` 独立于 TensorPlay 进行版本管理（semver，见 `pyproject.toml`）。
它针对 TensorPlay 为加速器预留的仓库外设备槽位，因此两个项目各自演进：

| 组件 | 版本 / 分支 |
| --- | --- |
| `tensorplay-mlu` | `0.1.0`（本仓库，`main` 分支） |
| TensorPlay | 任何带 `PrivateUse1` 槽位的发行版（`pip install tensorplay`） |
| Neuware 工具链 | 寒武纪开发者网站提供的 `CNToolkit` + `CNNL` |
| 已测卡型 | MLU590 系列（虚拟化、通用产品名） |

原生源码在首次加载时针对已安装的工具链编译，并缓存在
`~/.cache/tensorplay_extensions` 下，因此 `pip install -U tensorplay-mlu`
即可获得新内核，无需重新构建 TensorPlay。

## 开发

测试套件将每个内核与主机结果对比，需要寒武纪 MLU 与 Neuware 工具链：

```bash
pip install pytest
pytest tests
```

仓库外设备槽位的工作原理见 TensorPlay 仓库中的
[Adding a device backend](https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/source/notes/backends.md)。

## License

[Apache License 2.0](LICENSE)。

*Cambricon 与 Cambricon logo 是寒武纪科技股份有限公司的商标。本项目与寒武纪
无隶属关系，亦未获得寒武纪背书。*