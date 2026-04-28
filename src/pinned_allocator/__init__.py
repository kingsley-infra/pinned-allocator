"""
pinned_allocator — PyTorch CUDA allocator backed by CPU pinned memory.

Tensors allocated through this allocator report device='cuda' but their data
physically lives in CPU pinned (page-locked) memory, consuming zero GPU HBM.
The GPU accesses them via CUDA mapped memory (cudaHostRegisterMapped / UVA).

Usage
-----
    # Must be imported before any CUDA tensor is created
    import pinned_allocator

    w = torch.randn(4096, 4096, device="cuda")   # zero HBM

    # Switch to normal GPU HBM allocation at runtime
    pinned_allocator.use_pinned(False)
    x = torch.randn(1, 2048, 4096, device="cuda")  # uses HBM

    pinned_allocator.use_pinned(True)              # switch back
    print(pinned_allocator.is_pinned_mode())       # True

IMPORTANT
---------
Import this module before any code that initialises the CUDA context
(e.g. before torch.zeros(..., device="cuda"), torch.cuda.current_device(), etc.).
change_current_allocator raises if the default allocator is already initialised.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile

import torch
from torch.cuda.memory import CUDAPluggableAllocator, change_current_allocator

# .cpp source is shipped inside the package directory
_CPP_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pinned_alloc_ext.cpp")

_BUILD_DIR = os.path.join(tempfile.gettempdir(), "pinned_cuda_alloc")
_SO_PATH = os.path.join(_BUILD_DIR, "pinned_alloc_ext.so")


def _build_so() -> None:
    """Compile pinned_alloc_ext.so in a subprocess (avoids CUDA context init side-effect)."""
    os.makedirs(_BUILD_DIR, exist_ok=True)

    query = subprocess.run(
        [sys.executable, "-c",
         "from torch.utils.cpp_extension import include_paths, library_paths; "
         "print('|'.join(include_paths())); print('|'.join(library_paths()))"],
        capture_output=True, text=True, check=True,
    )
    lines = query.stdout.strip().splitlines()
    torch_includes = [f"-I{p}" for p in lines[0].split("|") if p]
    torch_lib_dirs = [f"-L{p}" for p in lines[1].split("|") if p]

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    cuda_includes = [f"-I{cuda_home}/include"]
    cuda_lib_dirs = [f"-L{cuda_home}/lib64"]

    cmd = [
        "g++", "-O2", "-fPIC", "-std=c++17", "-shared",
        *torch_includes, *cuda_includes,
        _CPP_SRC,
        *torch_lib_dirs, *cuda_lib_dirs,
        "-lcudart",
        "-o", _SO_PATH,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"pinned_allocator: failed to compile extension:\n{result.stderr}")


if not os.path.exists(_SO_PATH) or (os.path.getmtime(_CPP_SRC) > os.path.getmtime(_SO_PATH)):
    _build_so()

_so_path: str = _SO_PATH

_pluggable = CUDAPluggableAllocator(_so_path, "pinned_malloc", "pinned_free")
change_current_allocator(_pluggable)

# ── Runtime mode switch ───────────────────────────────────────────────────────

_lib = ctypes.cdll.LoadLibrary(_so_path)
_lib.pinned_set_mode.argtypes = [ctypes.c_bool]
_lib.pinned_set_mode.restype = None
_lib.pinned_get_mode.argtypes = []
_lib.pinned_get_mode.restype = ctypes.c_bool
_lib.pinned_lookup_host.argtypes = [ctypes.c_void_p]
_lib.pinned_lookup_host.restype = ctypes.c_void_p


def use_pinned(enabled: bool) -> None:
    """Switch the allocation backend.

    Parameters
    ----------
    enabled:
        True  — CPU pinned memory (default): device='cuda', data in CPU RAM, zero HBM.
        False — GPU HBM (cudaMalloc): device='cuda', data in HBM.

    Only tensors allocated *after* this call are affected.  Existing tensors
    retain their original backing and are freed correctly regardless of the
    current mode.
    """
    _lib.pinned_set_mode(enabled)


def is_pinned_mode() -> bool:
    """Return True if the current mode is CPU pinned memory."""
    return bool(_lib.pinned_get_mode())


# Default to normal cudaMalloc after import; use pin_empty() or use_pinned(True) explicitly.
use_pinned(False)

# CUDAPluggableAllocator does not support memory stats APIs; patch them to safe defaults.
torch.cuda.reset_peak_memory_stats = lambda device=None: None
torch.cuda.memory_stats = lambda device=None: {}
torch.cuda.memory_stats_as_nested_dict = lambda device=None: {}
torch.cuda.memory_allocated = lambda device=None: 0
torch.cuda.memory_reserved = lambda device=None: 0
torch.cuda.max_memory_allocated = lambda device=None: 0
torch.cuda.max_memory_reserved = lambda device=None: 0


def host_ptr_of(tensor: torch.Tensor) -> int:
    """Return the physical CPU address backing a pinned tensor (0 if GPU-backed)."""
    return _lib.pinned_lookup_host(ctypes.c_void_p(tensor.data_ptr())) or 0


def pin_empty(*size, dtype=None, device="cuda", **kwargs) -> torch.Tensor:
    """Like torch.empty(..., device='cuda') but always backed by CPU pinned memory.

    Drop-in replacement: pin_empty(m, n, dtype=dtype) allocates the same shape
    and dtype as torch.empty(m, n, dtype=dtype) while consuming zero GPU HBM.

    The global pinned mode is temporarily forced to True for the duration of
    this call and restored to its previous value afterward.
    """
    prev = is_pinned_mode()
    if not prev:
        use_pinned(True)
    try:
        return torch.empty(*size, dtype=dtype, device=device, **kwargs)
    finally:
        if not prev:
            use_pinned(False)
