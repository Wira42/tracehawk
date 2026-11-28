#pragma once
#include "serial.hpp"
#include <memory>

namespace pcb {
enum class CudaVariant { baseline, shared_weights, tiled, streams, cooperative };

struct CudaMetrics {
    double kernel_ms = 0;
    double download_ms = 0;
    bool tiled = false;
};

class CudaScanner {
public:
    CudaScanner(const Weights& weights, const std::uint8_t* test,
                const std::uint8_t* reference, int width, int height, int stride,
                CudaVariant variant = CudaVariant::cooperative);
    ~CudaScanner();
    std::vector<Detection> scan(float threshold);
    Scores first_window();
    CudaMetrics metrics() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};
}
