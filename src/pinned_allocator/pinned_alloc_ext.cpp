#include <cuda_runtime.h>
#include <unistd.h>
#include <stdlib.h>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>

static std::mutex g_map_mutex;
static std::unordered_map<void*, void*> g_dev_to_host;  // dev_ptr -> host_ptr (pinned only)
static std::atomic<bool> g_use_pinned{true};

static const size_t PAGE_SIZE = 4096;

// Switch allocation backend at runtime.
// true  = CPU pinned memory (cudaHostRegister, zero HBM)
// false = normal GPU HBM    (cudaMalloc)
extern "C"
void pinned_set_mode(bool use_pinned) {
    g_use_pinned.store(use_pinned);
}

extern "C"
bool pinned_get_mode() {
    return g_use_pinned.load();
}

static void* malloc_pinned(size_t size) {
    if (size == 0) size = 1;
    const size_t aligned_size = (size + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);

    void* host_ptr = nullptr;
    if (posix_memalign(&host_ptr, PAGE_SIZE, aligned_size) != 0) {
        fprintf(stderr, "[pinned_alloc] posix_memalign failed for size=%zu\n", aligned_size);
        return nullptr;
    }
    cudaError_t err = cudaHostRegister(host_ptr, aligned_size, cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        fprintf(stderr, "[pinned_alloc] cudaHostRegister failed: %s\n", cudaGetErrorString(err));
        free(host_ptr);
        return nullptr;
    }
    void* dev_ptr = nullptr;
    err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "[pinned_alloc] cudaHostGetDevicePointer failed: %s\n", cudaGetErrorString(err));
        cudaHostUnregister(host_ptr);
        free(host_ptr);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_map_mutex);
        g_dev_to_host[dev_ptr] = host_ptr;
    }
    return dev_ptr;
}

static void* malloc_gpu(size_t size, int device, cudaStream_t stream) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) {
        fprintf(stderr, "[pinned_alloc] cudaMalloc failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    // Store nullptr as host_ptr sentinel to distinguish from pinned allocations.
    {
        std::lock_guard<std::mutex> lk(g_map_mutex);
        g_dev_to_host[ptr] = nullptr;
    }
    return ptr;
}

extern "C"
void* pinned_malloc(size_t size, int device, cudaStream_t stream) {
    return g_use_pinned.load() ? malloc_pinned(size) : malloc_gpu(size, device, stream);
}

extern "C"
void pinned_free(void* dev_ptr, size_t size, int device, cudaStream_t stream) {
    if (!dev_ptr) return;

    void* host_ptr = nullptr;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_map_mutex);
        auto it = g_dev_to_host.find(dev_ptr);
        if (it == g_dev_to_host.end()) {
            fprintf(stderr, "[pinned_alloc] ERROR: unknown dev_ptr %p in pinned_free\n", dev_ptr);
            return;
        }
        host_ptr = it->second;
        found = true;
        g_dev_to_host.erase(it);
    }

    if (host_ptr != nullptr) {
        // Pinned path: host_ptr is the CPU allocation
        cudaHostUnregister(host_ptr);
        free(host_ptr);
    } else {
        // GPU path: dev_ptr came from cudaMalloc
        cudaFree(dev_ptr);
    }
}

// Test helper: reverse-lookup host pointer from device pointer
extern "C"
void* pinned_lookup_host(void* dev_ptr) {
    std::lock_guard<std::mutex> lk(g_map_mutex);
    auto it = g_dev_to_host.find(dev_ptr);
    return (it != g_dev_to_host.end()) ? it->second : nullptr;
}
