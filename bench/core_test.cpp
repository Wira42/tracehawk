#include "serial.hpp"
#include <limits>
#include <random>
#include <vector>
#include <stdexcept>

int main() {
    if (pcb::window_count(32, 32, 4) != 1 || pcb::window_count(640, 640, 4) != 23409) {
        throw std::runtime_error("Incorrect window counts");
    }
    pcb::Weights weights{};
    weights.values[144] = 2;
    weights.values[152] = 3;
    weights.values[1320] = 5;
    weights.values[3048] = 7;
    if (pcb::logits(weights, {}) != std::array<float, 3>{37, 0, 0}) {
        throw std::runtime_error("Incorrect CNN output");
    }
    pcb::Patch patch{};
    patch[pcb::patch_area] = 255;
    weights.values[9] = 1;
    if (pcb::logits(weights, patch)[0] != 52) {
        throw std::runtime_error("Incorrect reference channel or normalization");
    }
    if (!pcb::scan(weights, patch.data(), patch.data() + pcb::patch_area, 32, 32, 4, 0).empty()) {
        throw std::runtime_error("Normal predictions must be discarded");
    }
    const auto boxes = pcb::suppress({{31, 0, 1, .8f}, {32, 0, 1, .8f},
                                     {32, 0, 2, .7f}, {65, 0, 1, .6f}}, .3f);
    if (boxes.size() != 3 || boxes[0].x != 31 || boxes[1].class_id != 2 || boxes[2].x != 65) {
        throw std::runtime_error("Incorrect NMS result");
    }

    const auto same = [](const auto& a, const auto& b) {
        if (a.size() != b.size()) {
            throw std::runtime_error("Candidate count differs");
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].x != b[i].x || a[i].y != b[i].y ||
                a[i].class_id != b[i].class_id || a[i].score != b[i].score) {
                throw std::runtime_error("Candidate order or value differs");
            }
        }
    };
    std::array<std::uint8_t, 40 * 40> image{};
    pcb::Weights defect{};
    defect.values[3049] = 2;
    for (const auto schedule : {pcb::Schedule::static_rows, pcb::Schedule::dynamic_rows}) {
        for (int threads : {1, 2, 4, 8, 16}) {
            for (int height : {32, 40}) {
                int team_size = 0;
                const auto expected = pcb::scan(defect, image.data(), image.data(), 40, height, 4, .5f);
                const auto actual = pcb::scan_openmp(defect, image.data(), image.data(), 40, height,
                                                    4, .5f, threads, schedule, team_size);
                if (team_size < 1 || team_size > threads || expected.empty()) {
                    throw std::runtime_error("Unexpected team size or missing candidates");
                }
                same(expected, actual);
                same(pcb::suppress(expected, .3f), pcb::suppress(actual, .3f));
                same(pcb::scan_openmp(defect, image.data(), image.data(), 40, height, 4, 1,
                                      threads, schedule, team_size), std::vector<pcb::Detection>{});
            }
        }
        pcb::Weights overflow{};
        overflow.values[1320] = std::numeric_limits<float>::max();
        overflow.values[1304] = 2;
        int team_size = 0;
        bool caught = false;
        try {
            pcb::scan_openmp(overflow, image.data(), image.data(), 40, 40, 4, 0, 2, schedule, team_size);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        if (!caught) {
            throw std::runtime_error("Worker inference error did not propagate");
        }
    }

    // scan_shared must reproduce scan exactly (positions, classes and bit-identical scores).
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> weight(-0.3f, 0.3f);
        pcb::Weights random{};
        for (auto& value : random.values) {
            value = weight(rng);
        }
        struct Size { int width, height; };
        for (const Size size : {Size{32, 32}, Size{40, 40}, Size{96, 80}, Size{133, 101}}) {
            std::vector<std::uint8_t> test(std::size_t(size.width) * size.height), ref(test.size());
            for (auto& v : test) v = std::uint8_t(rng());
            for (auto& v : ref) v = std::uint8_t(rng());
            for (int stride : {2, 4, 5, 8, 12}) {  // 2 and 5 exercise the fallback path
                for (float threshold : {0.f, .5f}) {
                    const auto expected = pcb::scan(random, test.data(), ref.data(), size.width,
                                                    size.height, stride, threshold);
                    same(expected, pcb::scan_shared(random, test.data(), ref.data(), size.width,
                                                    size.height, stride, threshold));
                    for (const auto schedule : {pcb::Schedule::static_rows, pcb::Schedule::dynamic_rows}) {
                        for (int threads : {1, 2, 4, 8}) {
                            int team_size = 0;
                            same(expected, pcb::scan_shared_openmp(random, test.data(), ref.data(),
                                     size.width, size.height, stride, threshold, threads,
                                     schedule, team_size));
                            if (team_size < 1 || team_size > threads) {
                                throw std::runtime_error("Unexpected shared team size");
                            }
                        }
                    }
                }
            }
        }
        bool caught = false;
        try {
            pcb::scan_shared(random, nullptr, nullptr, 31, 40, 4, .5f);
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        if (!caught) {
            throw std::runtime_error("scan_shared must reject images smaller than 32x32");
        }
    }
}
