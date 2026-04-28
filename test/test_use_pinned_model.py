"""
测试 use_pinned(True) 上下文中模型权重初始化是否走 pinned memory。
模拟 text_encoder_loader.py 中的加载模式：
  use_pinned(True) → 创建模型参数 → use_pinned(False)
验证：参数在 cuda 设备上但不占 HBM，host_ptr != 0。
"""

import os
import subprocess

os.environ["CUDA_VISIBLE_DEVICES"] = "5"

import pinned_allocator  # noqa: E402  must be before any CUDA init

import torch
import torch.nn as nn

DEVICE = "cuda:0"
GPU_INDEX = 5
GB = 1024 ** 3


def hbm_used_gb() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--id", str(GPU_INDEX),
         "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out) / 1024


def sep(title):
    print(f"\n{'='*55}\n  {title}\n{'='*55}")


# 模拟一个简单的 transformer-like 模型（~10 GB 参数，float16）
# 每层 8192*8192*2 = 128 MB，80 层 = 10 GB
class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(80):
            setattr(self, f"w{i}", nn.Linear(8192, 8192, bias=False))


sep("baseline")
print(f"  HBM: {hbm_used_gb():.2f} GB")
print(f"  is_pinned_mode: {pinned_allocator.is_pinned_mode()}")

# ── 模拟 text_encoder_loader 的加载方式 ──────────────────────────────────────
sep("use_pinned(True) → 初始化模型权重")

pinned_allocator.use_pinned(True)

with torch.cuda.device(DEVICE):
    with torch.no_grad():
        model = FakeModel().to(dtype=torch.float16, device=DEVICE)

pinned_allocator.use_pinned(False)

print(f"  is_pinned_mode after: {pinned_allocator.is_pinned_mode()}  <-- should be False")
print(f"  HBM after model init: {hbm_used_gb():.2f} GB  <-- should be ~0")

# ── 逐参数验证 host_ptr ───────────────────────────────────────────────────────
sep("验证各参数的 host_ptr")

all_pinned = True
total_bytes = 0
for name, param in model.named_parameters():
    hptr = pinned_allocator.host_ptr_of(param)
    is_pin = hptr != 0
    if not is_pin:
        all_pinned = False
    nbytes = param.numel() * param.element_size()
    total_bytes += nbytes
    print(f"  {name:30s}  device={param.device}  pinned={is_pin}  host_ptr={hex(hptr)}")

print(f"\n  total param size : {total_bytes / GB:.3f} GB")
print(f"  all pinned       : {all_pinned}  <-- should be True")
print(f"  HBM used         : {hbm_used_gb():.2f} GB  <-- should be ~0")

# ── 验证前向传播仍然可用 ───────────────────────────────────────────────────────
sep("前向传播验证（pin weight × HBM activation）")

x = torch.randn(4, 8192, dtype=torch.float16, device=DEVICE)
out = model.w0(x)
print(f"  input  device: {x.device}")
print(f"  output device: {out.device}")
print(f"  output shape : {out.shape}")
print(f"  output mean  : {out.float().mean().item():.4f}")

# ── model.to(device) 搬运到 HBM ──────────────────────────────────────────────
sep("model.to(cuda) 搬运到 HBM")

print(f"  HBM before .to(cuda): {hbm_used_gb():.2f} GB")
import time
t0 = time.perf_counter()
model = model.to(DEVICE)
torch.cuda.synchronize()
elapsed_ms = (time.perf_counter() - t0) * 1e3
print(f"  HBM after  .to(cuda): {hbm_used_gb():.2f} GB  <-- should be ~10 GB")
print(f"  transfer time       : {elapsed_ms:.1f} ms")

all_on_hbm = True
for name, param in model.named_parameters():
    hptr = pinned_allocator.host_ptr_of(param)
    if hptr != 0:
        all_on_hbm = False
        print(f"  WARNING: {name} still pinned, host_ptr={hex(hptr)}")
print(f"  all moved to HBM    : {all_on_hbm}  <-- should be True")

# ── cleanup ───────────────────────────────────────────────────────────────────
del model, x, out
torch.cuda.empty_cache()
print(f"\n  after cleanup HBM: {hbm_used_gb():.2f} GB")
