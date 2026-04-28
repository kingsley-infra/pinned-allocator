"""
测试 compute-bound 矩阵乘法的性能影响：
  - weight 在 pin memory（CPU RAM，PCIe 访问）
  - activation 在 HBM（正常 cudaMalloc）
  - 对比基准：weight 也在 HBM

矩阵规模从小（memory-bound）到大（compute-bound）扫描，
观察 pin weight 在 compute-bound 区间的性能退化。
"""

import os
import subprocess
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "5"

import pinned_allocator  # noqa: E402

import torch

DEVICE = "cuda:0"
GPU_INDEX = 5
WARMUP = 5
ITERS = 50
DTYPE = torch.float16


def hbm_used_gb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--id", str(GPU_INDEX),
         "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out) / 1024


def bench(A: torch.Tensor, B: torch.Tensor) -> tuple[float, float]:
    """返回 (avg_ms, tflops)"""
    for _ in range(WARMUP):
        _ = A @ B
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(ITERS):
        out = A @ B
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) / ITERS * 1e3

    M, K = A.shape
    K2, N = B.shape
    flops = 2 * M * K * N
    tflops = flops / (elapsed_ms * 1e-3) / 1e12
    return elapsed_ms, tflops


print(f"baseline HBM: {hbm_used_gb():.2f} GB")
print(f"dtype={DTYPE}, device={DEVICE}\n")

# 测试规模：(M, K, N)
# K=N=4096 固定，M 从小到大 → 从 memory-bound 过渡到 compute-bound
shapes = [
    (1,    4096, 4096),
    (8,    4096, 4096),
    (64,   4096, 4096),
    (512,  4096, 4096),
    (2048, 4096, 4096),
    (8192, 4096, 4096),
]

header = f"{'M':>6}  {'K':>5}  {'N':>5}  {'HBM ms':>9}  {'HBM TFLOPS':>12}  {'pin ms':>9}  {'pin TFLOPS':>12}  {'slowdown':>9}"
print(header)
print("-" * len(header))

for M, K, N in shapes:
    act = torch.randn(M, K, dtype=DTYPE, device=DEVICE)  # activation: HBM

    # weight in HBM
    w_hbm = torch.randn(K, N, dtype=DTYPE, device=DEVICE)
    ms_hbm, tf_hbm = bench(act, w_hbm)

    # weight in pin memory
    w_pin = pinned_allocator.pin_empty(K, N, dtype=DTYPE)
    w_pin.copy_(w_hbm)  # 填入相同数值
    ms_pin, tf_pin = bench(act, w_pin)

    slowdown = ms_pin / ms_hbm

    print(f"{M:>6}  {K:>5}  {N:>5}  {ms_hbm:>9.3f}  {tf_hbm:>12.2f}  {ms_pin:>9.3f}  {tf_pin:>12.2f}  {slowdown:>8.2f}x")

    del act, w_hbm, w_pin
    torch.cuda.empty_cache()

print(f"\nfinal HBM: {hbm_used_gb():.2f} GB")
