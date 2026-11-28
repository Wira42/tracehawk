#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace pcb {
constexpr int patch_size = 32;
constexpr int patch_area = patch_size * patch_size;
using Patch = std::array<std::uint8_t, 2 * patch_area>;
using Scores = std::array<float, 3>;

struct Weights {
    std::array<float, 3051> values;
};

struct Detection {
    int x, y, class_id;
    float score;
};

Weights load_weights(const std::filesystem::path& path);
std::array<float, 3> logits(const Weights& weights, const Patch& patch);
void validate_scores(const Scores& scores);
void collect_detection(const Scores& scores, int x, int y, float threshold,
                       std::vector<Detection>& candidates);
std::size_t window_count(int width, int height, int stride);
std::vector<Detection> scan(const Weights& weights, const std::uint8_t* test,
                            const std::uint8_t* reference, int width, int height,
                            int stride, float threshold);
enum class Schedule { static_rows, dynamic_rows };
std::vector<Detection> scan_openmp(const Weights& weights, const std::uint8_t* test,
                                   const std::uint8_t* reference, int width, int height,
                                   int stride, float threshold, int threads,
                                   Schedule schedule, int& team_size);
std::vector<Detection> suppress(std::vector<Detection> candidates, float cutoff);
}

