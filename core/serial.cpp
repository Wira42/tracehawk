#include "serial.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <exception>
#include <omp.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace pcb {
Weights load_weights(const std::filesystem::path& path) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::ifstream file(path, std::ios::binary);
    std::array<unsigned char, 12204> bytes;
    if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
        file.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Expected a readable 12,204-byte weights file");
    }
    Weights weights;
    for (std::size_t i = 0; i < weights.values.size(); ++i) {
        std::uint32_t bits = 0;
        for (int byte = 0; byte < 4; ++byte) {
            bits |= std::uint32_t(bytes[4 * i + byte]) << (8 * byte);
        }
        std::memcpy(&weights.values[i], &bits, sizeof(bits));
        if (!std::isfinite(weights.values[i])) {
            throw std::runtime_error("Weights must be finite");
        }
    }
    return weights;
}

namespace {
template<int Side, int In, int Out>
void conv_pool(const float* input, const float* weights, float* output) {
    constexpr int pooled = (Side - 2) / 2;
    const float* bias = weights + Out * In * 9;
    for (int channel = 0; channel < Out; ++channel) {
        for (int y = 0; y < pooled; ++y) {
            for (int x = 0; x < pooled; ++x) {
                float best = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        float value = bias[channel];
                        for (int in = 0; in < In; ++in) {
                            for (int ky = 0; ky < 3; ++ky) {
                                for (int kx = 0; kx < 3; ++kx) {
                                    value += input[(in * Side + 2*y + dy + ky) * Side + 2*x + dx + kx]
                                           * weights[(channel * In + in) * 9 + ky * 3 + kx];
                                }
                            }
                        }
                        best = std::max(best, value);
                    }
                }
                output[(channel * pooled + y) * pooled + x] = best;
            }
        }
    }
}

int grid_size(int dimension, int stride) {
    if (dimension < patch_size || stride < 1) {
        throw std::invalid_argument("Images must be at least 32x32 and stride must be positive");
    }
    return (dimension - patch_size) / stride + 1;
}
}

std::array<float, 3> logits(const Weights& weights, const Patch& patch) {
    std::array<float, 2 * patch_area> input;
    std::array<float, 8 * 15 * 15> first;
    std::array<float, 576> second;
    std::transform(patch.begin(), patch.end(), input.begin(),
                   [](std::uint8_t value) { return value / 255.0f; });
    const float* values = weights.values.data();
    conv_pool<32, 2, 8>(input.data(), values, first.data());
    conv_pool<15, 8, 16>(first.data(), values + 152, second.data());
    std::array<float, 3> result;
    for (int label = 0; label < 3; ++label) {
        float score = values[3048 + label];
        for (int i = 0; i < 576; ++i) {
            score += second[i] * values[1320 + 576 * label + i];
        }
        result[label] = score;
    }
    validate_scores(result);
    return result;
}

void validate_scores(const Scores& scores) {
    for (float score : scores) {
        if (!std::isfinite(score)) {
            throw std::runtime_error("Non-finite model output");
        }
    }
}

void collect_detection(const Scores& scores, int x, int y, float threshold,
                       std::vector<Detection>& candidates) {
    const auto winner = std::max_element(scores.begin(), scores.end());
    const int label = int(winner - scores.begin());
    if (label == 0) {
        return;
    }
    float sum = 0;
    for (float score : scores) {
        sum += std::exp(score - *winner);
    }
    const float probability = 1 / sum;
    if (probability >= threshold) {
        candidates.push_back({x, y, label, probability});
    }
}

std::size_t window_count(int width, int height, int stride) {
    return std::size_t(grid_size(width, stride)) * grid_size(height, stride);
}

namespace {
void scan_row(const Weights& weights, const std::uint8_t* test,
              const std::uint8_t* reference, int width, int columns,
              int stride, int y, float threshold, std::vector<Detection>& candidates) {
    Patch patch;
    for (int column = 0; column < columns; ++column) {
        const int x = column * stride;
        for (int dy = 0; dy < patch_size; ++dy) {
            const std::size_t offset = std::size_t(y + dy) * width + x;
            std::copy_n(test + offset, patch_size, patch.data() + dy * patch_size);
            std::copy_n(reference + offset, patch_size, patch.data() + patch_area + dy * patch_size);
        }
        collect_detection(logits(weights, patch), x, y, threshold, candidates);
    }
}
}

std::vector<Detection> scan(const Weights& weights, const std::uint8_t* test,
                            const std::uint8_t* reference, int width, int height,
                            int stride, float threshold) {
    const int columns = grid_size(width, stride);
    const int rows = grid_size(height, stride);
    std::vector<Detection> candidates;
    for (int row = 0; row < rows; ++row) {
        scan_row(weights, test, reference, width, columns, stride, row * stride, threshold, candidates);
    }
    return candidates;
}

std::vector<Detection> scan_openmp(const Weights& weights, const std::uint8_t* test,
                                   const std::uint8_t* reference, int width, int height,
                                   int stride, float threshold, int threads,
                                   Schedule schedule, int& team_size) {
    if (threads < 1) {
        throw std::invalid_argument("Thread count must be positive");
    }
    const int columns = grid_size(width, stride);
    const int rows = grid_size(height, stride);
    struct Row {
        std::vector<Detection> candidates;
        std::exception_ptr error;
    };
    std::vector<Row> results(rows);
    const auto process = [&](int row) {
        if (row == 0) {
            team_size = omp_get_num_threads();
        }
        try {
            scan_row(weights, test, reference, width, columns, stride, row * stride,
                     threshold, results[row].candidates);
        } catch (...) {
            results[row].error = std::current_exception();
        }
    };
    if (schedule == Schedule::dynamic_rows) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int row = 0; row < rows; ++row) {
            process(row);
        }
    } else {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int row = 0; row < rows; ++row) {
            process(row);
        }
    }
    std::size_t count = 0;
    for (const auto& row : results) {
        if (row.error) {
            std::rethrow_exception(row.error);
        }
        count += row.candidates.size();
    }
    std::vector<Detection> candidates;
    candidates.reserve(count);
    for (const auto& row : results) {
        candidates.insert(candidates.end(), row.candidates.begin(), row.candidates.end());
    }
    return candidates;
}

namespace {
// 3x3 valid convolution + ReLU + 2x2 max-pool over a whole feature map. Output layout is
// [channel][y][x] with row stride pw. The summation order matches conv_pool, so results are
// bit-identical to the per-window path.
void conv_pool_map(const float* in, int in_ch, std::size_t ch_stride, int row_stride, int out_ch,
                   int ph, int pw, const float* weights, float* out, int threads, Schedule schedule) {
    const float* bias = weights + out_ch * in_ch * 9;
    const auto job = [&](int j) {
        const int c = j / ph, y = j % ph;
        for (int x = 0; x < pw; ++x) {
            float best = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    float value = bias[c];
                    for (int i = 0; i < in_ch; ++i) {
                        for (int ky = 0; ky < 3; ++ky) {
                            for (int kx = 0; kx < 3; ++kx) {
                                value += in[i * ch_stride + std::size_t(2*y + dy + ky) * row_stride + 2*x + dx + kx]
                                       * weights[(c * in_ch + i) * 9 + ky * 3 + kx];
                            }
                        }
                    }
                    best = std::max(best, value);
                }
            }
            out[(std::size_t(c) * ph + y) * pw + x] = best;
        }
    };
    const int jobs = out_ch * ph;
    if (threads > 1 && schedule == Schedule::dynamic_rows) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int j = 0; j < jobs; ++j) {
            job(j);
        }
    } else if (threads > 1) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int j = 0; j < jobs; ++j) {
            job(j);
        }
    } else {
        for (int j = 0; j < jobs; ++j) {
            job(j);
        }
    }
}

std::vector<Detection> scan_shared_impl(const Weights& weights, const std::uint8_t* test,
                                        const std::uint8_t* reference, int width, int height,
                                        int stride, float threshold, int threads,
                                        Schedule schedule, int& team_size) {
    if (threads < 1) {
        throw std::invalid_argument("Thread count must be positive");
    }
    team_size = 1;
    if (stride % 4 != 0) {  // pooling grids would not line up: use the per-window path
        return threads > 1 ? scan_openmp(weights, test, reference, width, height, stride,
                                         threshold, threads, schedule, team_size)
                           : scan(weights, test, reference, width, height, stride, threshold);
    }
    const int columns = grid_size(width, stride);
    const int rows = grid_size(height, stride);
    const float* values = weights.values.data();

    const std::ptrdiff_t pixels = std::ptrdiff_t(width) * height;
    std::vector<float> image(2 * std::size_t(pixels));
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
    for (std::ptrdiff_t i = 0; i < pixels; ++i) {
        image[i] = test[i] / 255.0f;
        image[pixels + i] = reference[i] / 255.0f;
    }
    const int pw = (width - 2) / 2, ph = (height - 2) / 2;   // pooled conv1 map
    const int qw = (pw - 2) / 2, qh = (ph - 2) / 2;          // pooled conv2 map
    std::vector<float> first(8 * std::size_t(ph) * pw);
    std::vector<float> second(16 * std::size_t(qh) * qw);
    conv_pool_map(image.data(), 2, std::size_t(pixels), width, 8, ph, pw, values,
                  first.data(), threads, schedule);
    conv_pool_map(first.data(), 8, std::size_t(ph) * pw, pw, 16, qh, qw, values + 152,
                  second.data(), threads, schedule);

    struct Row {
        std::vector<Detection> candidates;
        std::exception_ptr error;
    };
    std::vector<Row> results(rows);
    const auto process = [&](int row) {
        if (row == 0) {
            team_size = omp_get_num_threads();
        }
        try {
            const int y = row * stride;
            std::array<float, 576> features;
            for (int column = 0; column < columns; ++column) {
                const int x = column * stride;
                const float* crop = second.data() + std::size_t(y / 4) * qw + x / 4;
                for (int c = 0; c < 16; ++c) {
                    for (int j = 0; j < 6; ++j) {
                        for (int i = 0; i < 6; ++i) {
                            features[c * 36 + j * 6 + i] =
                                crop[(std::size_t(c) * qh + j) * qw + i];
                        }
                    }
                }
                Scores scores;
                for (int label = 0; label < 3; ++label) {
                    float score = values[3048 + label];
                    for (int i = 0; i < 576; ++i) {
                        score += features[i] * values[1320 + 576 * label + i];
                    }
                    scores[label] = score;
                }
                validate_scores(scores);
                collect_detection(scores, x, y, threshold, results[row].candidates);
            }
        } catch (...) {
            results[row].error = std::current_exception();
        }
    };
    if (threads > 1 && schedule == Schedule::dynamic_rows) {
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int row = 0; row < rows; ++row) {
            process(row);
        }
    } else if (threads > 1) {
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int row = 0; row < rows; ++row) {
            process(row);
        }
    } else {
        for (int row = 0; row < rows; ++row) {
            process(row);
        }
    }
    std::vector<Detection> candidates;
    for (const auto& row : results) {
        if (row.error) {
            std::rethrow_exception(row.error);
        }
        candidates.insert(candidates.end(), row.candidates.begin(), row.candidates.end());
    }
    return candidates;
}
}

std::vector<Detection> scan_shared(const Weights& weights, const std::uint8_t* test,
                                   const std::uint8_t* reference, int width, int height,
                                   int stride, float threshold) {
    int team_size = 1;
    return scan_shared_impl(weights, test, reference, width, height, stride, threshold, 1,
                            Schedule::static_rows, team_size);
}

std::vector<Detection> scan_shared_openmp(const Weights& weights, const std::uint8_t* test,
                                          const std::uint8_t* reference, int width, int height,
                                          int stride, float threshold, int threads,
                                          Schedule schedule, int& team_size) {
    return scan_shared_impl(weights, test, reference, width, height, stride, threshold, threads,
                            schedule, team_size);
}

std::vector<Detection> suppress(std::vector<Detection> candidates, float cutoff) {
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Detection& a, const Detection& b) { return a.score > b.score; });
    using Cell = std::pair<int, int>;
    std::array<std::map<Cell, std::vector<std::size_t>>, 2> grids;
    std::vector<Detection> accepted;
    for (const Detection& candidate : candidates) {
        auto& grid = grids.at(candidate.class_id - 1);
        const int col = candidate.x / patch_size;
        const int row = candidate.y / patch_size;
        bool blocked = false;
        for (int y = row - 1; y <= row + 1 && !blocked; ++y) {
            for (int x = col - 1; x <= col + 1 && !blocked; ++x) {
                const auto cell = grid.find({x, y});
                if (cell == grid.end()) {
                    continue;
                }
                for (const auto index : cell->second) {
                    const auto& other = accepted[index];
                    const int overlap = std::max(0, patch_size - std::abs(candidate.x - other.x))
                                      * std::max(0, patch_size - std::abs(candidate.y - other.y));
                    if (float(overlap) / (2 * patch_area - overlap) > cutoff) {
                        blocked = true;
                        break;
                    }
                }
            }
        }
        if (!blocked) {
            grid[{col, row}].push_back(accepted.size());
            accepted.push_back(candidate);
        }
    }
    return accepted;
}
}

