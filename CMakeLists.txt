cmake_minimum_required(VERSION 3.20)
project(pcb LANGUAGES CXX)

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
target_link_libraries(pcb_cli PRIVATE pcb_core windowscodecs ole32)

add_library(libpcb SHARED core/libpcb.cpp)
target_link_libraries(libpcb PRIVATE pcb_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(pcb_core_test bench/core_test.cpp)
    target_link_libraries(pcb_core_test PRIVATE pcb_core)
    add_test(NAME pcb_core_test COMMAND pcb_core_test)
endif()

