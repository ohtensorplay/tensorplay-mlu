# Performance

`benchmark/bench_mlu_vs_torch.py` in the TensorPlay repository runs this
backend against `torch + torch_mlu` on the same card, one framework per
process, identical workloads. These are ratios on a Cambricon MLU590-series
card (TF32 on both sides, median of 50 timed iterations); below 1.00 means
TensorPlay is faster:

| Case | torch ms | tensorplay ms | tp/torch |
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

Elementwise, reduction and memory operators are as fast as or faster than
`torch_mlu`; host→device copies match it and **device→host copies are about
5× faster**.

```bash
cd <tensorplay-repo>
BENCH_FP32_PRECISION=high python benchmark/bench_mlu_vs_torch.py --per-case
```

## A note on TF32

`torch_mlu` always runs float32 matmuls in TF32 — its `allow_tf32` setter is a
no-op in the shipped build. The benchmark defaults to TF32 on both sides
(`BENCH_FP32_PRECISION=high`) for a like-for-like comparison; set
`BENCH_FP32_PRECISION=highest` to force full float32 on the TensorPlay side.

## Distributed scaling

`benchmark/bench_mlu_distributed.py` in the TensorPlay repository covers the
CNCL collectives across ranks.
