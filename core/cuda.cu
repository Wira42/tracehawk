#include "cuda.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace pcb {
namespace {
constexpr int batch_size = 4096;
constexpr int block_size = 128;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template<class T>
struct DeviceBuffer {
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)), "CUDA allocation");
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const T* source, std::size_t count) {
        check(cudaMemcpy(data, source, count * sizeof(T), cudaMemcpyHostToDevice), "CUDA upload");
    }
    T* data = nullptr;
};

template<int Side, int In, int Out>
__device__ void conv_pool(const float* input, const float* weights, float* output,
                          int thread, int threads) {
    constexpr int pooled = (Side - 2) / 2;
    for (int i = thread; i < Out * pooled * pooled; i += threads) {
        const int channel = i / (pooled * pooled);
        const int y = i / pooled % pooled;
        const int x = i % pooled;
        float best = 0;
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                float value = weights[Out * In * 9 + channel];
                for (int in = 0; in < In; ++in) {
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            value += input[(in * Side + 2*y + dy + ky) * Side + 2*x + dx + kx]
                                   * weights[(channel * In + in) * 9 + ky * 3 + kx];
                        }
                    }
                }
                best = fmaxf(best, value);
            }
        }
        output[i] = best;
    }
}

__device__ float classify(const float* features, const float* weights, int label) {
    float score = weights[3048 + label];
    for (int i = 0; i < 576; ++i) {
        score += features[i] * weights[1320 + 576 * label + i];
    }
    return score;
}

__global__ void infer(const std::uint8_t* test, const std::uint8_t* reference,
                      const float* weights, int width, int columns, int stride,
                      std::size_t base, float* output) {
    __shared__ float input[2 * patch_area];
    __shared__ float first[8 * 15 * 15];
    __shared__ float second[576];
    const std::size_t window = base + blockIdx.x;
    const int x = int(window % columns) * stride;
    const int y = int(window / columns) * stride;
    for (int i = threadIdx.x; i < patch_area; i += block_size) {
        const auto offset = std::size_t(y + i / patch_size) * width + x + i % patch_size;
        input[i] = test[offset] / 255.0f;
        input[patch_area + i] = reference[offset] / 255.0f;
    }
    __syncthreads();
    conv_pool<32, 2, 8>(input, weights, first, threadIdx.x, block_size);
    __syncthreads();
    conv_pool<15, 8, 16>(first, weights + 152, second, threadIdx.x, block_size);
    __syncthreads();
    const int label = threadIdx.x;
    if (label < 3) {
        output[3 * blockIdx.x + label] = classify(second, weights, label);
    }
}

constexpr int warp_windows = 32;
constexpr int weight_count = 3051;
static_assert(batch_size % warp_windows == 0);

template<bool SharedWeights, bool Tiled>
__global__ void infer_thread(const std::uint8_t* test, const std::uint8_t* reference,
                             const float* weights, int width, int columns, int stride,
                             std::size_t base, std::size_t row_slots, float* output) {
    extern __shared__ float storage[];
    [[maybe_unused]] auto* tile = reinterpret_cast<std::uint8_t*>(storage + weight_count);
    const auto slot = base + std::size_t(blockIdx.x) * warp_windows;
    const int column = int(slot % row_slots);
    const int y = int(slot / row_slots) * stride;
    const int x = column * stride;
    const int lane = threadIdx.x;
    const int tile_width = Tiled ? 32 + (min(warp_windows, columns - column) - 1) * stride : 0;
    [[maybe_unused]] const int tile_area = tile_width * patch_size;
    if constexpr (SharedWeights) {
        for (int i = lane; i < weight_count; i += warp_windows) {
            storage[i] = weights[i];
        }
        weights = storage;
    }
    if constexpr (Tiled) {
        for (int i = lane; i < tile_area; i += warp_windows) {
            const auto offset = std::size_t(y + i / tile_width) * width + x + i % tile_width;
            tile[i] = test[offset];
            tile[tile_area + i] = reference[offset];
        }
    }
    if constexpr (SharedWeights) __syncthreads();
    if (column + lane >= columns) return;

    float input[2 * patch_area];
    float first[8 * 15 * 15];
    float second[576];
    for (int i = 0; i < patch_area; ++i) {
        if constexpr (Tiled) {
            const int offset = (i / patch_size) * tile_width + lane * stride + i % patch_size;
            input[i] = tile[offset] / 255.0f;
            input[patch_area + i] = tile[tile_area + offset] / 255.0f;
        } else {
            const auto offset = std::size_t(y + i / patch_size) * width +
                                x + lane * stride + i % patch_size;
            input[i] = test[offset] / 255.0f;
            input[patch_area + i] = reference[offset] / 255.0f;
        }
    }
    conv_pool<32, 2, 8>(input, weights, first, 0, 1);
    conv_pool<15, 8, 16>(first, weights + 152, second, 0, 1);
    for (int label = 0; label < 3; ++label) {
        output[3 * (blockIdx.x * warp_windows + lane) + label] = classify(second, weights, label);
    }
}

struct Batch {
    DeviceBuffer<float> device{3 * batch_size};
    std::vector<float> pageable;
    float* host = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, kernel_end = nullptr, end = nullptr;

    explicit Batch(bool pinned) {
        try {
            if (pinned) {
                check(cudaMallocHost(reinterpret_cast<void**>(&host), 3 * batch_size * sizeof(float)),
                      "CUDA pinned result allocation");
            } else {
                pageable.resize(3 * batch_size);
                host = pageable.data();
            }
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "CUDA stream creation");
            check(cudaEventCreate(&start), "CUDA event creation");
            check(cudaEventCreate(&kernel_end), "CUDA event creation");
            check(cudaEventCreate(&end), "CUDA event creation");
        } catch (...) {
            release();
            throw;
        }
    }

    void release() noexcept {
        if (stream) cudaStreamSynchronize(stream);
        if (start) cudaEventDestroy(start);
        if (kernel_end) cudaEventDestroy(kernel_end);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
        if (host && pageable.empty()) cudaFreeHost(host);
    }

    ~Batch() { release(); }
};
}

struct CudaScanner::State {
    const std::size_t windows;
    const int width, columns, stride;
    const std::size_t pixels;
    const CudaVariant variant;
    const std::size_t row_slots, slots;
    DeviceBuffer<std::uint8_t> test, reference;
    DeviceBuffer<float> weights;
    Batch first;
    std::unique_ptr<Batch> second;
    CudaMetrics metrics;
    std::size_t shared_bytes = 0;

    State(const Weights& model, const std::uint8_t* test_image, const std::uint8_t* ref_image,
          int image_width, int height, int step, CudaVariant implementation)
        : windows(window_count(image_width, height, step)), width(image_width),
          columns((width - patch_size) / step + 1), stride(step),
          pixels(std::size_t(width) * height), variant(implementation),
          // Pad each row so a warp never spans two rows of windows.
          row_slots(variant == CudaVariant::cooperative ? std::size_t(columns) :
                    (std::size_t(columns) + warp_windows - 1) / warp_windows * warp_windows),
          slots(windows / columns * row_slots), test(pixels), reference(pixels),
          weights(model.values.size()), first(variant == CudaVariant::streams) {
        test.upload(test_image, pixels);
        reference.upload(ref_image, pixels);
        weights.upload(model.values.data(), model.values.size());
        if (variant == CudaVariant::streams) second = std::make_unique<Batch>(true);
        if (variant == CudaVariant::tiled || variant == CudaVariant::streams) {
            int device = 0, limit = 0;
            check(cudaGetDevice(&device), "CUDA device query");
            check(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlock, device),
                  "CUDA shared-memory limit");
            const auto bytes = weight_count * sizeof(float) +
                2 * patch_size * (patch_size + std::size_t(std::min(columns, warp_windows) - 1) * stride);
            if (stride < patch_size && columns > 1 && bytes <= std::size_t(limit)) {
                shared_bytes = bytes;
                metrics.tiled = true;
            }
        }
    }

    void launch(Batch& batch, std::size_t base, int count) {
        check(cudaEventRecord(batch.start, batch.stream), "CUDA timing start");
        if (variant == CudaVariant::cooperative) {
            infer<<<count, block_size, 0, batch.stream>>>(test.data, reference.data, weights.data,
                width, columns, stride, base, batch.device.data);
        } else if (metrics.tiled) {
            infer_thread<true, true><<<count / warp_windows, warp_windows, shared_bytes, batch.stream>>>(
                test.data, reference.data, weights.data, width, columns, stride, base, row_slots, batch.device.data);
        } else if (variant == CudaVariant::baseline) {
            infer_thread<false, false><<<count / warp_windows, warp_windows, 0, batch.stream>>>(
                test.data, reference.data, weights.data, width, columns, stride, base, row_slots, batch.device.data);
        } else {
            infer_thread<true, false><<<count / warp_windows, warp_windows, weight_count * sizeof(float), batch.stream>>>(
                test.data, reference.data, weights.data, width, columns, stride, base, row_slots, batch.device.data);
        }
        check(cudaGetLastError(), "CUDA kernel launch");
        check(cudaEventRecord(batch.kernel_end, batch.stream), "CUDA kernel timing");
        check(cudaMemcpyAsync(batch.host, batch.device.data, 3 * count * sizeof(float),
                              cudaMemcpyDeviceToHost, batch.stream), "CUDA result transfer");
        check(cudaEventRecord(batch.end, batch.stream), "CUDA transfer timing");
    }

    void finish(Batch& batch) {
        check(cudaEventSynchronize(batch.end), "CUDA batch synchronization");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, batch.start, batch.kernel_end), "CUDA kernel elapsed time");
        metrics.kernel_ms += ms;
        check(cudaEventElapsedTime(&ms, batch.kernel_end, batch.end), "CUDA transfer elapsed time");
        metrics.download_ms += ms;
    }

    Scores scores(const Batch& batch, int i) const {
        Scores result{batch.host[3*i], batch.host[3*i + 1], batch.host[3*i + 2]};
        validate_scores(result);
        return result;
    }
};

CudaScanner::CudaScanner(const Weights& weights, const std::uint8_t* test,
                         const std::uint8_t* reference, int width, int height, int stride,
                         CudaVariant variant)
    : state_(std::make_unique<State>(weights, test, reference, width, height, stride, variant)) {}

CudaScanner::~CudaScanner() = default;

Scores CudaScanner::first_window() {
    auto& state = *state_;
    state.launch(state.first, 0, state.variant == CudaVariant::cooperative ? 1 : warp_windows);
    state.finish(state.first);
    return state.scores(state.first, 0);
}

CudaMetrics CudaScanner::metrics() const { return state_->metrics; }

std::vector<Detection> CudaScanner::scan(float threshold) {
    auto& state = *state_;
    state.metrics.kernel_ms = state.metrics.download_ms = 0;
    std::vector<Detection> candidates;
    const auto count_at = [&](std::size_t base) {
        return int(std::min<std::size_t>(batch_size, state.slots - base));
    };
    auto* current = &state.first;
    auto* next = state.second.get();
    state.launch(*current, 0, count_at(0));
    for (std::size_t base = 0; base < state.slots; base += batch_size) {
        const int count = count_at(base);
        const auto next_base = base + batch_size;
        if (next && next_base < state.slots) state.launch(*next, next_base, count_at(next_base));
        state.finish(*current);
        for (int i = 0; i < count; ++i) {
            const auto window = base + i;
            const auto column = window % state.row_slots;
            if (column >= std::size_t(state.columns)) continue;
            collect_detection(state.scores(*current, i), int(column) * state.stride,
                              int(window / state.row_slots) * state.stride, threshold, candidates);
        }
        if (next) std::swap(current, next);
        else if (next_base < state.slots) state.launch(*current, next_base, count_at(next_base));
    }
    return candidates;
}
}
