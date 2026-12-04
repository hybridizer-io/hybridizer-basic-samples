#include <cuda_runtime.h>

#include <limits>
#include <new>

#include "mc_math.h"
#include "mc_native.h"

namespace {
struct State {
    int blocks;
    int threads;
    std::size_t lanes;
    int device = 0;
    double* sum = nullptr;
    double* sum_sq = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
};

__global__ void mc_native_kernel(int paths, double* sum, double* sum_sq) {
    const std::uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t lanes = gridDim.x * blockDim.x;
    double s, s2;
    mc::lane_totals(lane, lanes, static_cast<std::uint32_t>(paths), s, s2);
    sum[lane] = s;
    sum_sq[lane] = s2;
}

cudaError_t cleanup(State* s) {
    cudaError_t first = cudaSuccess;
    auto record = [&first](cudaError_t err) {
        if (first == cudaSuccess && err != cudaSuccess) first = err;
    };
    if (s->stop) record(cudaEventDestroy(s->stop));
    if (s->start) record(cudaEventDestroy(s->start));
    if (s->sum_sq) record(cudaFree(s->sum_sq));
    if (s->sum) record(cudaFree(s->sum));
    delete s;
    return first;
}

cudaError_t check_device(const State* s) {
    int device = -1;
    const auto err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    return device == s->device ? cudaSuccess : cudaErrorInvalidDevice;
}
}  // namespace

#if defined(_WIN32)
#define MC_EXPORT extern "C" __declspec(dllexport)
#else
#define MC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

MC_EXPORT int mc_create(int blocks, int threads, void** state) {
    if (!state) return cudaErrorInvalidValue;
    *state = nullptr;
    if (blocks <= 0 || threads <= 0 ||
        blocks > std::numeric_limits<int>::max() / threads)
        return cudaErrorInvalidValue;

    int device;
    auto err = cudaGetDevice(&device);
    if (err != cudaSuccess) return err;
    cudaDeviceProp props{};
    err = cudaGetDeviceProperties(&props, device);
    if (err != cudaSuccess) return err;
    if (threads > props.maxThreadsPerBlock || threads > props.maxThreadsDim[0] ||
        blocks > props.maxGridSize[0]) return cudaErrorInvalidConfiguration;

    const auto lanes = static_cast<std::size_t>(blocks) * threads;
    if (lanes > std::numeric_limits<std::size_t>::max() / sizeof(double))
        return cudaErrorInvalidValue;
    auto* s = new (std::nothrow) State{blocks, threads, lanes, device};
    if (!s) return cudaErrorMemoryAllocation;
    const auto bytes = lanes * sizeof(double);
    err = cudaMalloc(reinterpret_cast<void**>(&s->sum), bytes);
    if (err == cudaSuccess) err = cudaMalloc(reinterpret_cast<void**>(&s->sum_sq), bytes);
    if (err == cudaSuccess) err = cudaEventCreate(&s->start);
    if (err == cudaSuccess) err = cudaEventCreate(&s->stop);
    if (err != cudaSuccess) {
        cleanup(s);
        return err;
    }
    *state = s;
    return cudaSuccess;
}

// Call on the same thread/device as the managed wrapper. State is not
// concurrency-safe and host arrays must each have blocks*threads doubles.
MC_EXPORT int mc_run(void* state, int paths, double* sum, double* sum_sq, float* kernel_ms) {
    if (!state || paths <= 0 || !sum || !sum_sq || sum == sum_sq)
        return cudaErrorInvalidValue;
    auto* s = static_cast<State*>(state);
    cudaError_t err;
    if (kernel_ms) {
        err = cudaEventRecord(s->start, nullptr);
        if (err != cudaSuccess) return err;
    }
    mc_native_kernel<<<s->blocks, s->threads>>>(paths, s->sum, s->sum_sq);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (kernel_ms) {
        err = cudaEventRecord(s->stop, nullptr);
        if (err != cudaSuccess) return err;
    }
    const auto bytes = s->lanes * sizeof(double);
    err = cudaMemcpy(sum, s->sum, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess)
        err = cudaMemcpy(sum_sq, s->sum_sq, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess && kernel_ms)
        err = cudaEventElapsedTime(kernel_ms, s->start, s->stop);
    return err;
}

MC_EXPORT int mc_destroy(void* state) {
    if (!state) return cudaSuccess;
    auto* s = static_cast<State*>(state);
    const auto err = check_device(s);
    if (err != cudaSuccess) return err;
    return cleanup(s);
}
