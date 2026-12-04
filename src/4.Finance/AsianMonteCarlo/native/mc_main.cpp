#include "mc_native.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <cuda_runtime_api.h>

namespace {

using Clock = std::chrono::steady_clock;

void check(int status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
            cudaGetErrorString(static_cast<cudaError_t>(status)));
    }
}

struct StateDeleter {
    void operator()(void* state) const noexcept {
        if (state) (void)mc_destroy(state);
    }
};

int positive(int argc, char** argv, int index, int fallback, int min, int max) {
    if (argc <= index) return fallback;
    const std::string_view text(argv[index]);
    int value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        value < min || value > max) {
        throw std::invalid_argument("Invalid argument " + std::to_string(index) +
            " (expected " + std::to_string(min) + ".." + std::to_string(max) + ").");
    }
    return value;
}

void usage(std::ostream& out) {
    out << "Usage: mc-native [paths blocks threads repetitions warmup]\n";
}

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

int run(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }
    if (argc > 6) throw std::invalid_argument("Too many arguments.");
    const int paths = positive(argc, argv, 1, 33554432, 2, 1300000000);
    const int blocks = positive(argc, argv, 2, 304, 1, 4096);
    const int threads = positive(argc, argv, 3, 256, 1, 1024);
    const int repetitions = positive(argc, argv, 4, 5, 1, std::numeric_limits<int>::max() - 1);
    const int warmup = positive(argc, argv, 5, 3, 1, std::numeric_limits<int>::max());

    const auto lanes = static_cast<std::size_t>(blocks) * threads;
    std::vector<double> sum(lanes, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> sum_sq(lanes, std::numeric_limits<double>::quiet_NaN());
    void* raw = nullptr;
    check(mc_create(blocks, threads, &raw), "mc_create");
    std::unique_ptr<void, StateDeleter> state(raw);
    const auto launch = [&] {
        // Disable CUDA events here so this is comparable to the C# caller.
        check(mc_run(state.get(), paths, sum.data(), sum_sq.data(), nullptr), "mc_run");
    };
    for (int i = 0; i < warmup; ++i) launch();

    std::cout.imbue(std::locale::classic());
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::cout << "mode,paths,blocks,threads,rep,call_ms,end_to_end_ms,price,stderr\n";
    for (int rep = 1; rep <= repetitions; ++rep) {
        const auto start = Clock::now();
        launch();
        const auto returned = Clock::now();
        double total = 0, total_sq = 0;
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            total += sum[lane];
            total_sq += sum_sq[lane];
        }
        // Match the C# host's reduction order and unbiased sample variance.
        const double mean = total / paths;
        const double variance = std::max(0.0, (total_sq - total * mean) / (paths - 1));
        const double discount = std::exp(-0.05);
        const double price = discount * mean;
        const double stderr = discount * std::sqrt(variance / paths);
        const auto done = Clock::now();
        if (!std::isfinite(total_sq) || !std::isfinite(price) || !std::isfinite(stderr))
            throw std::runtime_error("Invalid benchmark result.");
        std::cout << "cpp-native," << paths << ',' << blocks << ',' << threads << ',' << rep
                  << ',' << milliseconds(returned - start) << ',' << milliseconds(done - start)
                  << ',' << price << ',' << stderr << '\n';
    }
    check(mc_destroy(state.release()), "mc_destroy");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        if (dynamic_cast<const std::invalid_argument*>(&e)) usage(std::cerr);
        return 1;
    }
}
