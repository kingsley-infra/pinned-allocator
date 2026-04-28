"""
实验：验证 pin memory 不占用 GPU HBM
- 在 GPU:5 上分配 40G pin memory（数据物理在 CPU RAM）
- 再在 GPU:5 上分配 40G HBM tensor
- 观察每步的 GPU HBM 占用，确认 pin 部分不消耗 HBM
"""

import subprocess
import torch
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "5"

import pinned_allocator  # noqa: E402  must import before any CUDA init

DEVICE = "cuda:0"  # after CUDA_VISIBLE_DEVICES remapping, GPU5 -> cuda:0
GPU_INDEX = 5       # physical GPU index for nvidia-smi query
GB = 1024 ** 3


def hbm_used_gb() -> float:
    """Query physical GPU HBM usage via nvidia-smi (MiB -> GB)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--id", str(GPU_INDEX),
         "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out) / 1024  # MiB -> GB


def sep(title: str) -> None:
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


# ── Baseline ──────────────────────────────────────────────────────────────────
sep("Baseline (no tensors allocated)")
print(f"  HBM used : {hbm_used_gb():.2f} GB")

# ── Step 1: allocate 40 GB via pin memory ─────────────────────────────────────
sep("Step 1 — allocate 40 GB pin memory (CPU-backed, device='cuda')")
pinned_allocator.use_pinned(True)

PIN_BYTES = 40 * GB
# float32: 4 bytes/element
pin_tensor = torch.empty(PIN_BYTES // 4, dtype=torch.float32, device=DEVICE)

print(f"  pin_tensor.device      : {pin_tensor.device}")
print(f"  pin_tensor.data_ptr()  : {hex(pin_tensor.data_ptr())}")
host_ptr = pinned_allocator.host_ptr_of(pin_tensor)
print(f"  host CPU ptr           : {hex(host_ptr)}")
print(f"  is_pinned_mode()       : {pinned_allocator.is_pinned_mode()}")
print(f"  HBM used               : {hbm_used_gb():.2f} GB  <-- should be ~0")

# ── Step 2: allocate 40 GB HBM tensor ────────────────────────────────────────
sep("Step 2 — allocate 40 GB HBM tensor (cudaMalloc)")
pinned_allocator.use_pinned(False)

hbm_tensor = torch.empty(PIN_BYTES // 4, dtype=torch.float32, device=DEVICE)

print(f"  hbm_tensor.device      : {hbm_tensor.device}")
print(f"  HBM used               : {hbm_used_gb():.2f} GB  <-- should be ~40")

# ── Step 3: switch back and allocate another 4 GB pin ────────────────────────
sep("Step 3 — allocate another 4 GB pin (HBM should stay ~40 GB)")
pinned_allocator.use_pinned(True)

pin_tensor2 = torch.empty(4 * GB // 4, dtype=torch.float32, device=DEVICE)
print(f"  HBM used               : {hbm_used_gb():.2f} GB  <-- should still be ~40")

# ── Summary ───────────────────────────────────────────────────────────────────
sep("Summary")
total_logical_gb = (pin_tensor.numel() + hbm_tensor.numel() + pin_tensor2.numel()) * 4 / GB
print(f"  Total logical 'cuda' tensors : {total_logical_gb:.1f} GB")
print(f"  Actual HBM consumed          : {hbm_used_gb():.2f} GB")
print(f"  HBM saved by pin memory      : {total_logical_gb - hbm_used_gb():.1f} GB")

# ── Cleanup ───────────────────────────────────────────────────────────────────
del pin_tensor, hbm_tensor, pin_tensor2
torch.cuda.empty_cache()
print(f"\n  After cleanup — HBM used : {hbm_used_gb():.2f} GB")
