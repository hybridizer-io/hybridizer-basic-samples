#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define MC_HD __host__ __device__
#else
#define MC_HD
#endif

namespace mc {
MC_HD inline std::uint32_t mix(std::uint32_t x) {
    x ^= x >> 16;
    x *= UINT32_C(0x7feb352d);
    x ^= x >> 15;
    x *= UINT32_C(0x846ca68b);
    return x ^ (x >> 16);
}

MC_HD inline double payoff(std::uint32_t path) {
    constexpr unsigned steps = 512;
    constexpr float up = 1.0088780126085894f, down = 0.99120011290003818f;
    constexpr std::uint32_t threshold = UINT32_C(2161720499);
    std::uint32_t state = mix(path ^ UINT32_C(0x9e3779b9));
    if (!state) state = 1u;
    float spot = 100.0f, sum = 0.0f;
    for (unsigned j = 0; j < steps; ++j) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        spot *= state < threshold ? up : down;
        sum += spot;
    }
    const float cash = sum * (1.0f / steps) - 100.0f;
    return cash > 0.0f ? cash : 0.0f;
}

// One result per logical lane. The host reduces/discounts; neither GPU does
// extra reduction work or returns individual paths.
MC_HD inline void lane_totals(std::uint32_t lane, std::uint32_t lanes,
                             std::uint32_t paths, double& sum, double& sum_sq) {
    double s = 0.0, s2 = 0.0;
    for (std::uint32_t path = lane; path < paths; path += lanes) {
        const double v = payoff(path);
        s += v;
        s2 += v * v;
    }
    sum = s;
    sum_sq = s2;
}
}  // namespace mc
#undef MC_HD
