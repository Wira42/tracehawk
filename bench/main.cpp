#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#else
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#include "stb_image.h"
#include <cstdlib>
#endif
#include "serial.hpp"
#ifdef PCB_ENABLE_CUDA
#include "cuda.hpp"
#else
constexpr auto cuda_disabled = "CUDA backend requires a build with -DPCB_ENABLE_CUDA=ON";
#endif

#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <climits>
#include <type_traits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

struct Image {
    int width, height;
    std::vector<std::uint8_t> pixels;
};

void check_size(unsigned long long width, unsigned long long height) {
    if (width < 32 || height < 32 || width > INT_MAX || height > INT_MAX ||
        width * height > std::numeric_limits<unsigned>::max()) {
        throw std::runtime_error("Image dimensions are unsupported");
    }
}

#ifdef _WIN32
using Microsoft::WRL::ComPtr;

void check(HRESULT result, const char* message) {
    if (FAILED(result)) {
        throw std::runtime_error(message);
    }
}

struct ComSession {
    ComSession() { check(CoInitializeEx(nullptr, COINIT_MULTITHREADED), "Cannot initialize COM"); }
    ~ComSession() { CoUninitialize(); }
};

Image decode(IWICImagingFactory* factory, const std::filesystem::path& path) {
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                             WICDecodeMetadataCacheOnDemand, &decoder),
          "Cannot open image");
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0, &frame), "Cannot read image frame");
    UINT width = 0, height = 0;
    check(frame->GetSize(&width, &height), "Cannot read image dimensions");
    check_size(width, height);
    ComPtr<IWICFormatConverter> converter;
    check(factory->CreateFormatConverter(&converter), "Cannot create grayscale converter");
    check(converter->Initialize(frame.Get(), GUID_WICPixelFormat8bppGray, WICBitmapDitherTypeNone,
                                nullptr, 0, WICBitmapPaletteTypeCustom),
          "Cannot convert image to grayscale");
    Image image{int(width), int(height), std::vector<std::uint8_t>(std::size_t(width) * height)};
    check(converter->CopyPixels(nullptr, width, UINT(image.pixels.size()), image.pixels.data()),
          "Cannot decode image pixels");
    return image;
}
#else
// Same grayscale formula as Pillow's convert("L"): (19595 R + 38470 G + 7471 B + 0x8000) >> 16.
Image decode(const std::filesystem::path& path) {
    int width = 0, height = 0, channels = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgb(
        stbi_load(path.string().c_str(), &width, &height, &channels, 3), &stbi_image_free);
    if (!rgb) {
        throw std::runtime_error(std::string("Cannot open image: ") + stbi_failure_reason());
    }
    check_size(width, height);
    Image image{width, height, std::vector<std::uint8_t>(std::size_t(width) * height)};
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        const unsigned r = rgb.get()[3 * i], g = rgb.get()[3 * i + 1], b = rgb.get()[3 * i + 2];
        image.pixels[i] = std::uint8_t((19595 * r + 38470 * g + 7471 * b + 0x8000) >> 16);
    }
    return image;
}
#endif

void usage() {
    std::cout << "pcb_cli detect --weights FILE --test IMAGE --ref IMAGE "
                 "[--stride 4] [--threshold 0.50] [--nms-iou 0.30] [--warmup 0] [--runs 1] [--backend serial|openmp|serial-shared|openmp-shared|cuda] [--threads 4] [--schedule static|dynamic]\n"
                 "pcb_cli logits --weights FILE --patch FILE [--backend serial|cuda]\n"
                 "CUDA options for either command: [--cuda-variant baseline|shared-weights|tiled|streams|cooperative]\n";
}

using Options = std::map<std::wstring, std::wstring>;

std::wstring take(Options& options, const wchar_t* key, const wchar_t* fallback = nullptr) {
    auto value = options.extract(key);
    if (!value.empty()) {
        return std::move(value.mapped());
    }
    if (fallback) {
        return fallback;
    }
    throw std::invalid_argument("Missing required option (see --help)");
}

template<typename T>
T parse_number(const std::wstring& value, T minimum, T maximum) {
    std::size_t end = 0;
    T number;
    if constexpr (std::is_same_v<T, int>) {
        number = std::stoi(value, &end);
    } else {
        number = std::stof(value, &end);
    }
    if (end != value.size() || !std::isfinite(number) || number < minimum || number > maximum) {
        throw std::invalid_argument("Numeric option is out of range or invalid");
    }
    return number;
}

void require_empty(const Options& options) {
    if (!options.empty()) {
        throw std::invalid_argument("Unrecognized option (see --help)");
    }
}

struct Timing {
    double scan, nms, total;
    int team_size;
};

#ifdef PCB_ENABLE_CUDA
std::pair<pcb::CudaVariant, const char*> cuda_variant(Options& options) {
    const auto name = take(options, L"--cuda-variant", L"cooperative");
    using V = pcb::CudaVariant;
    if (name == L"baseline") return {V::baseline, "baseline"};
    if (name == L"shared-weights") return {V::shared_weights, "shared-weights"};
    if (name == L"tiled") return {V::tiled, "tiled"};
    if (name == L"streams") return {V::streams, "streams"};
    if (name == L"cooperative") return {V::cooperative, "cooperative"};
    throw std::invalid_argument("Unknown CUDA variant (see --help)");
}
#endif

void detect(Options options, const pcb::Weights& weights, double load_ms) {
    const auto test_path = take(options, L"--test");
    const auto ref_path = take(options, L"--ref");
    const int stride = parse_number(take(options, L"--stride", L"4"), 1, INT_MAX);
    const int warmup = parse_number(take(options, L"--warmup", L"0"), 0, INT_MAX);
    const int runs = parse_number(take(options, L"--runs", L"1"), 1, INT_MAX);
    const float threshold = parse_number(take(options, L"--threshold", L"0.50"), 0.f, 1.f);
    const float nms = parse_number(take(options, L"--nms-iou", L"0.30"), 0.f, 1.f);
    const auto backend = take(options, L"--backend", L"serial");
    const bool cuda = backend == L"cuda";
    if (backend != L"serial" && backend != L"openmp" && backend != L"serial-shared" &&
        backend != L"openmp-shared" && !cuda) {
        throw std::invalid_argument("Backend must be serial, openmp, serial-shared, openmp-shared, or cuda");
    }
    const bool shared = backend == L"serial-shared" || backend == L"openmp-shared";
#ifndef PCB_ENABLE_CUDA
    if (cuda) {
        throw std::invalid_argument(cuda_disabled);
    }
#endif
    const bool parallel = backend == L"openmp" || backend == L"openmp-shared";
    int threads = 1;
    auto schedule = pcb::Schedule::static_rows;
    if (parallel) {
        threads = parse_number(take(options, L"--threads", L"4"), 1, INT_MAX);
        const auto name = take(options, L"--schedule", L"static");
        if (name != L"static" && name != L"dynamic") {
            throw std::invalid_argument("Schedule must be static or dynamic");
        }
        if (name == L"dynamic") {
            schedule = pcb::Schedule::dynamic_rows;
        }
    }
#ifdef PCB_ENABLE_CUDA
    const auto variant = cuda ? cuda_variant(options) :
        std::make_pair(pcb::CudaVariant::cooperative, "cooperative");
#endif
    require_empty(options);

    const auto decode_start = Clock::now();
#ifdef _WIN32
    ComSession com;
    ComPtr<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                           IID_PPV_ARGS(factory.GetAddressOf())), "Cannot create WIC factory");
    const Image test = decode(factory.Get(), test_path);
    const Image ref = decode(factory.Get(), ref_path);
#else
    const Image test = decode(test_path);
    const Image ref = decode(ref_path);
#endif
    const double decode_ms = ms(decode_start);
    if (test.width != ref.width || test.height != ref.height) {
        throw std::invalid_argument("Test and reference dimensions must match");
    }

    const auto windows = pcb::window_count(test.width, test.height, stride);
#ifdef PCB_ENABLE_CUDA
    std::unique_ptr<pcb::CudaScanner> scanner;
    std::vector<pcb::CudaMetrics> cuda_runs;
    double cuda_setup_ms = 0;
    if (cuda) {
        const auto start = Clock::now();
        scanner = std::make_unique<pcb::CudaScanner>(weights, test.pixels.data(), ref.pixels.data(),
                                                    test.width, test.height, stride, variant.first);
        cuda_setup_ms = ms(start);
    }
#endif
    std::vector<pcb::Detection> detections;
    const auto run = [&]() {
        const auto start = Clock::now();
        int team_size = 1;
        auto candidates =
#ifdef PCB_ENABLE_CUDA
            scanner ? scanner->scan(threshold) :
#endif
            shared
            ? pcb::scan_shared_openmp(weights, test.pixels.data(), ref.pixels.data(), test.width,
                                      test.height, stride, threshold, threads, schedule, team_size)
            : parallel
            ? pcb::scan_openmp(weights, test.pixels.data(), ref.pixels.data(), test.width,
                               test.height, stride, threshold, threads, schedule, team_size)
            : pcb::scan(weights, test.pixels.data(), ref.pixels.data(), test.width,
                        test.height, stride, threshold);
        const auto scanned = Clock::now();
        auto result = pcb::suppress(std::move(candidates), nms);
        const auto end = Clock::now();
        detections = std::move(result);
        return Timing{ms(start, scanned), ms(scanned, end), ms(start, end), team_size};
    };
    for (int i = 0; i < warmup; ++i) {
        run();
    }
    std::vector<Timing> timings;
    for (int i = 0; i < runs; ++i) {
        timings.push_back(run());
#ifdef PCB_ENABLE_CUDA
        if (scanner) cuda_runs.push_back(scanner->metrics());
#endif
    }

    std::cout << "{\"width\":" << test.width << ",\"height\":" << test.height
              << ",\"stride\":" << stride << ",\"window_count\":" << windows
              << ",\"weight_load_ms\":" << load_ms << ",\"image_decode_ms\":" << decode_ms
              << ",\"backend\":\"" << (cuda ? "cuda" : parallel ? (shared ? "openmp-shared" : "openmp")
                                         : (shared ? "serial-shared" : "serial")) << "\"";
#ifdef PCB_ENABLE_CUDA
    if (cuda) {
        std::cout << ",\"cuda_setup_ms\":" << cuda_setup_ms
                  << ",\"cuda_variant\":\"" << variant.second << "\""
                  << ",\"cuda_tiled\":" << (scanner->metrics().tiled ? "true" : "false");
    }
#endif
    if (parallel) {
        std::cout << ",\"threads\":" << threads << ",\"schedule\":\""
                  << (schedule == pcb::Schedule::dynamic_rows ? "dynamic" : "static") << "\"";
    }
    std::cout << ",\"runs\":[";
    for (std::size_t i = 0; i < timings.size(); ++i) {
        const auto& t = timings[i];
        std::cout << (i ? "," : "") << "{\"scan_ms\":" << t.scan << ",\"nms_ms\":" << t.nms
                  << ",\"total_ms\":" << t.total;
#ifdef PCB_ENABLE_CUDA
        if (scanner) {
            std::cout << ",\"cuda_kernel_ms\":" << cuda_runs[i].kernel_ms
                      << ",\"cuda_download_ms\":" << cuda_runs[i].download_ms;
        }
#endif
        if (parallel) {
            std::cout << ",\"team_size\":" << t.team_size;
        }
        std::cout << "}";
    }

    const auto summary = [&](double Timing::*field) {
        double mean = 0;
        for (const auto& t : timings) {
            mean += t.*field;
        }
        mean /= timings.size();
        double variance = 0;
        for (const auto& t : timings) {
            const double delta = t.*field - mean;
            variance += delta * delta;
        }
        std::cout << "{\"mean\":" << mean << ",\"stddev\":"
                  << std::sqrt(variance / timings.size()) << "}";
        return mean;
    };
    std::cout << "],\"summary\":{\"scan_ms\":";
    summary(&Timing::scan);
    std::cout << ",\"nms_ms\":";
    summary(&Timing::nms);
    std::cout << ",\"total_ms\":";
    const double mean = summary(&Timing::total);
    std::cout << ",\"windows_per_second\":";
    if (mean > 0) {
        std::cout << 1000.0 * windows / mean;
    } else {
        std::cout << "null";
    }
    std::cout << "},\"detections\":[";
    for (std::size_t i = 0; i < detections.size(); ++i) {
        const auto& box = detections[i];
        std::cout << (i ? "," : "") << "{\"x\":" << box.x << ",\"y\":" << box.y
                  << ",\"w\":" << pcb::patch_size << ",\"h\":" << pcb::patch_size
                  << ",\"class_id\":" << box.class_id << ",\"score\":" << box.score << "}";
    }
    std::cout << "]}\n";
}
}

namespace {
int run(int argc, wchar_t** argv) {
    try {
        if (argc == 2 && std::wstring(argv[1]) == L"--help") {
            usage();
            return 0;
        }
        const std::wstring command = argc > 1 ? argv[1] : L"";
        if ((command != L"detect" && command != L"logits") || argc % 2 != 0) {
            throw std::invalid_argument("Expected detect or logits with option/value pairs (see --help)");
        }
        Options options;
        for (int i = 2; i < argc; i += 2) {
            if (!options.emplace(argv[i], argv[i + 1]).second) {
                throw std::invalid_argument("Duplicate option");
            }
        }
        const auto path = take(options, L"--weights");
        const auto start = Clock::now();
        const auto weights = pcb::load_weights(path);
        const double load_ms = ms(start);
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (command == L"detect") {
            detect(std::move(options), weights, load_ms);
        } else {
            const std::filesystem::path patch_path = take(options, L"--patch");
            const auto backend = take(options, L"--backend", L"serial");
            if (backend != L"serial" && backend != L"cuda") {
                throw std::invalid_argument("Logits backend must be serial or cuda");
            }
#ifdef PCB_ENABLE_CUDA
            const auto variant = backend == L"cuda" ? cuda_variant(options).first :
                pcb::CudaVariant::cooperative;
#endif
#ifndef PCB_ENABLE_CUDA
            if (backend == L"cuda") {
                throw std::invalid_argument(cuda_disabled);
            }
#endif
            require_empty(options);
            std::ifstream file(patch_path, std::ios::binary);
            pcb::Patch patch;
            if (!file.read(reinterpret_cast<char*>(patch.data()), patch.size()) ||
                file.peek() != std::char_traits<char>::eof()) {
                throw std::runtime_error("Expected a readable 2,048-byte patch");
            }
            const auto scores =
#ifdef PCB_ENABLE_CUDA
                backend == L"cuda"
                ? pcb::CudaScanner(weights, patch.data(), patch.data() + pcb::patch_area,
                                   pcb::patch_size, pcb::patch_size, 1, variant).first_window()
                :
#endif
                pcb::logits(weights, patch);
            std::cout << "[" << scores[0] << "," << scores[1] << "," << scores[2] << "]\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "pcb_cli: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) { return run(argc, argv); }
#else
int main(int argc, char** argv) {
    std::vector<std::wstring> storage;
    std::vector<wchar_t*> wide;
    for (int i = 0; i < argc; ++i) {
        std::wstring text(std::mbstowcs(nullptr, argv[i], 0) + 1, L'\0');
        if (std::mbstowcs(text.data(), argv[i], text.size()) == std::size_t(-1)) {
            std::cerr << "pcb_cli: Invalid multibyte argument\n";
            return 1;
        }
        text.pop_back();
        storage.push_back(std::move(text));
    }
    for (auto& text : storage) wide.push_back(text.data());
    return run(argc, wide.data());
}
#endif
