#include "serial.hpp"
#ifdef PCB_ENABLE_CUDA
#include "cuda.hpp"
#endif
#include <chrono>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#define PCB_EXPORT extern "C" __declspec(dllexport)
#else
#define PCB_EXPORT extern "C" __attribute__((visibility("default")))
#endif

struct Box {
    int x, y, w, h, class_id;
    float score;
};

struct Timings {
    double scan_ms, total_ms, cuda_setup_ms;
};

PCB_EXPORT unsigned pcb_backends() noexcept {
#ifdef PCB_ENABLE_CUDA
    return 7;
#else
    return 3;
#endif
}

PCB_EXPORT int detect_defects(
    const std::uint8_t* test, std::size_t test_size,
    const std::uint8_t* reference, std::size_t reference_size,
    int width, int height, const wchar_t* weights_path, int mode, int stride, int threads,
    Box* boxes, std::size_t capacity, std::size_t* count, Timings* timing,
    char* error, std::size_t error_size) noexcept {
    if (count) *count = 0;
    if (timing) *timing = {};
    if (error && error_size) *error = '\0';
    try {
        if (!count || !timing || (!boxes && capacity) || !test || !reference ||
            !weights_path || !*weights_path || threads < 1) {
            throw std::invalid_argument("Invalid detector arguments");
        }
        if (mode < 0 || mode > 2 || !(pcb_backends() & (1u << mode))) {
            throw std::invalid_argument("Requested backend is unavailable in this DLL");
        }
        pcb::window_count(width, height, stride);
        const auto pixels = std::size_t(width) * height;
        if (pixels != test_size || pixels != reference_size) {
            throw std::invalid_argument("Grayscale buffer lengths must match image dimensions");
        }
        const auto weights = pcb::load_weights(weights_path);
        using Clock = std::chrono::steady_clock;
        const auto elapsed = [](auto start, auto end) {
            return std::chrono::duration<double, std::milli>(end - start).count();
        };
        auto start = Clock::now();
        std::vector<pcb::Detection> candidates;
        constexpr float threshold = 0.50f;
#ifdef PCB_ENABLE_CUDA
        if (mode == 2) {
            pcb::CudaScanner scanner(weights, test, reference, width, height, stride);
            const auto ready = Clock::now();
            timing->cuda_setup_ms = elapsed(start, ready);
            start = ready;
            candidates = scanner.scan(threshold);
            timing->scan_ms = elapsed(start, Clock::now());
        } else
#endif
        {
            int team_size = 1;
            candidates = mode == 1
                ? pcb::scan_openmp(weights, test, reference, width, height, stride, threshold,
                                   threads, pcb::Schedule::static_rows, team_size)
                : pcb::scan(weights, test, reference, width, height, stride, threshold);
            timing->scan_ms = elapsed(start, Clock::now());
        }
        const auto nms_start = Clock::now();
        const auto detections = pcb::suppress(std::move(candidates), 0.30f);
        timing->total_ms = timing->scan_ms + elapsed(nms_start, Clock::now());
        *count = detections.size();
        if (*count > capacity) {
            if (error && error_size) std::snprintf(error, error_size, "Output buffer is too small");
            return 2;
        }
        for (std::size_t i = 0; i < *count; ++i) {
            const auto& box = detections[i];
            boxes[i] = {box.x, box.y, pcb::patch_size, pcb::patch_size, box.class_id, box.score};
        }
        return 0;
    } catch (const std::exception& failure) {
        if (error && error_size) std::snprintf(error, error_size, "%s", failure.what());
    } catch (...) {
        if (error && error_size) std::snprintf(error, error_size, "Unknown detector error");
    }
    return 1;
}
