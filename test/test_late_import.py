"""
最小复现：CUDA context 已初始化后再 import pinned_allocator 会报错
  RuntimeError: Can't swap an already initialized allocator
"""
import pinned_allocator  # noqa: E402

import torch

# 触发 CUDA context 初始化
_ = torch.zeros(1, device="cuda")

# 此时再 import pinned_allocator → change_current_allocator 报错
import pinned_allocator  # noqa: E402
