cmake_minimum_required(VERSION 3.20)
project(pcb LANGUAGES CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # pcb_core (static) is linked into libpcb (shared)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(pcb_core STATIC core/serial.cpp)
target_include_directories(pcb_core PUBLIC core)
target_compile_features(pcb_core PUBLIC cxx_std_17)

target_link_libraries(pcb_core PRIVATE OpenMP::OpenMP_CXX)

option(PCB_ENABLE_CUDA "Build the CUDA inference backend" OFF)
if(PCB_ENABLE_CUDA)
    enable_language(CUDA)
    target_sources(pcb_core PRIVATE core/cuda.cu)
    set_target_properties(pcb_core PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(pcb_core PUBLIC PCB_ENABLE_CUDA)
    target_compile_options(pcb_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
endif()

add_executable(pcb_cli bench/main.cpp)
if(WIN32)
    target_link_libraries(pcb_cli PRIVATE pcb_core windowscodecs ole32)
else()
    # Linux: image decoding uses the single-header stb_image (public domain).
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/stb_image.h")
        message(FATAL_ERROR "Missing third_party/stb_image.h. Run:\n"
            "  mkdir -p third_party && wget -O third_party/stb_image.h "
            "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h")
    endif()
    target_include_directories(pcb_cli PRIVATE third_party)
    target_link_libraries(pcb_cli PRIVATE pcb_core)
endif()

add_library(libpcb SHARED core/libpcb.cpp)
set_target_properties(libpcb PROPERTIES PREFIX "")  # libpcb.so / libpcb.dll, not liblibpcb.so
target_link_libraries(libpcb PRIVATE pcb_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(pcb_core_test bench/core_test.cpp)
    target_link_libraries(pcb_core_test PRIVATE pcb_core)
    add_test(NAME pcb_core_test COMMAND pcb_core_test)
endif()

