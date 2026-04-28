import pinned_allocator
import torch
import time

pinned_allocator.use_pinned(True)

# ans = pinned_allocator.pin_empty(1024*1024*1024*40, dtype=torch.float16)
ans = torch.randn(1024*1024*4096, device="cuda:3")
# .pin_memory() # 分配在 Host 锁页内存
print("alloc")
time.sleep(60)
print(ans[0])