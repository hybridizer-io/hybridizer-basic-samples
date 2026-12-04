#include <cuda.h>
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#if CUDA_VERSION >= 13000
using KernelRecord = CUpti_ActivityKernel10;
#else
using KernelRecord = CUpti_ActivityKernel9;
#endif

namespace {
void CUPTIAPI allocate(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 1u << 20;
    *max_records = 0;
    *buffer = static_cast<uint8_t*>(std::malloc(*size));
    if (!*buffer) std::abort();
}
void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* buffer, size_t, size_t valid) {
    if (valid) {
        CUpti_Activity* activity = nullptr;
        CUptiResult status;
        while ((status = cuptiActivityGetNextRecord(buffer, valid, &activity)) == CUPTI_SUCCESS) {
            if (activity->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
            const auto* kernel = reinterpret_cast<const KernelRecord*>(activity);
            if (kernel->start && kernel->end >= kernel->start)
                std::fprintf(stderr, "MC_KERNEL\t%llu\t%s\n",
                    static_cast<unsigned long long>(kernel->end-kernel->start), kernel->name);
        }
        if (status != CUPTI_ERROR_MAX_LIMIT_REACHED)
            std::fprintf(stderr, "MC_TRACE_ERROR\t%d\n", int(status));
        size_t dropped = 0;
        if (cuptiActivityGetNumDroppedRecords(context, stream, &dropped) == CUPTI_SUCCESS && dropped)
            std::fprintf(stderr, "MC_TRACE_DROP\t%zu\n", dropped);
    }
    std::free(buffer);
}
}
extern "C" int mc_trace_start() {
    auto rc = cuptiActivityRegisterCallbacks(allocate, complete);
    if (rc != CUPTI_SUCCESS) return int(rc);
    return int(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
}
extern "C" int mc_trace_stop() {
    auto rc = cuptiActivityFlushAll(0);
    auto end = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    return int(rc != CUPTI_SUCCESS ? rc : end);
}
