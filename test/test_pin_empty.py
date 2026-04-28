"""
测试 pin_empty：
1. 验证 pin_empty 分配的 tensor 确实不占 HBM
2. 测量 pin tensor 与 HBM tensor 的读取带宽（PCIe vs HBM）
3. 验证 pin tensor 可以与普通 HBM tensor 做矩阵乘法
"""

import os
import subprocess
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "5"

import pinned_allocator  # noqa: E402  must import before any CUDA init

import torch

DEVICE = "cuda:0"
GPU_INDEX = 5
GB = 1024 ** 3

ROWS = 8192
COLS = 4096
WARMUP = 3
ITERS = 20


def hbm_used_gb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--id", str(GPU_INDEX),
         "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out) / 1024


def sep(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ── 1. HBM 占用验证 ──────────────────────────────────────────────────────────
sep("1. pin_empty 不占用 HBM")

print(f"  baseline HBM : {hbm_used_gb():.2f} GB")

pin_t = pinned_allocator.pin_empty(ROWS, COLS, dtype=torch.float16)
pin_t.fill_(1.0)

print(f"  pin_empty({ROWS}, {COLS}, float16)")
print(f"  device         : {pin_t.device}")
print(f"  shape          : {pin_t.shape}")
print(f"  host_ptr       : {hex(pinned_allocator.host_ptr_of(pin_t))}  (0 = HBM-backed)")
print(f"  HBM after alloc: {hbm_used_gb():.2f} GB  <-- should be ~0")
print(f"  is_pinned_mode after pin_empty: {pinned_allocator.is_pinned_mode()}  <-- should be False")

# ── 2. 带宽测试 ───────────────────────────────────────────────────────────────
sep("2. 读取带宽：pin memory (PCIe) vs HBM")

hbm_t = torch.empty(ROWS, COLS, dtype=torch.float16, device=DEVICE)
hbm_t.fill_(1.0)

nbytes = ROWS * COLS * 2  # float16 = 2 bytes


def measure_bandwidth(t: torch.Tensor, label: str) -> None:
    dst = torch.empty_like(t)
    # warmup
    for _ in range(WARMUP):
        dst.copy_(t)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(ITERS):
        dst.copy_(t)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / ITERS

    bw = nbytes / elapsed / GB
    print(f"  {label:30s}  {bw:.2f} GB/s  (latency {elapsed*1e3:.3f} ms)")


measure_bandwidth(hbm_t,  "HBM tensor  (cudaMalloc)")
measure_bandwidth(pin_t,  "pin tensor  (pin_empty) ")

# ── 3. 矩阵乘法：pin @ hbm ────────────────────────────────────────────────────
sep("3. 矩阵乘法：pin_empty tensor @ HBM tensor")

# pin_t  shape: [ROWS, COLS]   (ROWS x COLS)
# hbm_w  shape: [COLS, COLS]   (COLS x COLS)
hbm_w = torch.randn(COLS, COLS, dtype=torch.float16, device=DEVICE)

# warmup
for _ in range(WARMUP):
    out = pin_t @ hbm_w
torch.cuda.synchronize()

start = time.perf_counter()
for _ in range(ITERS):
    out = pin_t @ hbm_w
torch.cuda.synchronize()
elapsed = (time.perf_counter() - start) / ITERS

print(f"  pin_t {list(pin_t.shape)} @ hbm_w {list(hbm_w.shape)}")
print(f"  output shape   : {list(out.shape)}")
print(f"  output dtype   : {out.dtype}")
print(f"  output device  : {out.device}")
print(f"  mean (sanity)  : {out.float().mean().item():.4f}  (expect ~0)")
print(f"  avg latency    : {elapsed*1e3:.3f} ms")

# ── cleanup ───────────────────────────────────────────────────────────────────
del pin_t, hbm_t, hbm_w, out
torch.cuda.empty_cache()
print(f"\n  after cleanup HBM: {hbm_used_gb():.2f} GB")
