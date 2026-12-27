cmake_minimum_required(VERSION 3.26)
project(seventy_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 70-real)
option(SEVENTY_LINEINFO "Add line information for profilers" OFF)

find_package(CUDAToolkit 12.0 REQUIRED)
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
  message(FATAL_ERROR "CUDA ${CUDAToolkit_VERSION} cannot compile for sm_70. Use CUDA 12.x (12.9 recommended).")
endif()

file(GLOB SEVENTY_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/csrc/*.cu)
add_library(seventy_kernels SHARED ${SEVENTY_SOURCES})
target_include_directories(seventy_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/csrc)
# The CUDA runtime is the shared libcudart.so.12 of the nvidia-cuda-runtime-cu12 wheel that PyTorch installs
# (site-packages/nvidia/cuda_runtime/lib, found from the install folder seventy/_lib). The static runtime would
# need glibc 2.34 (its pthread symbols) on the machine that runs the wheel; the shared one keeps the library at
# glibc 2.28, the same as PyTorch (wheel tag manylinux_2_28, tests/test_kernel_library.py).
set_target_properties(seventy_kernels PROPERTIES
  CUDA_RUNTIME_LIBRARY Shared
  INSTALL_RPATH "$ORIGIN/../../nvidia/cuda_runtime/lib"
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_compile_options(seventy_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xptxas=-warn-spills>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${SEVENTY_LINEINFO}>>:-lineinfo>)
target_link_options(seventy_kernels PRIVATE -Wl,--no-undefined)

install(TARGETS seventy_kernels LIBRARY DESTINATION seventy/_lib)

# The CPU expert kernels: Intel CPUs from Skylake to Cascade Lake run a jump that crosses or ends on a 32-byte
# boundary more slowly (the JCC erratum update), so that a kernel changed speed by up to a third with its place in the
# library. The assembler keeps the jumps inside 32-byte blocks (binutils 2.34 and later).
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-Wa,-mbranches-within-32B-boundaries" SEVENTY_CPU_JCC_ALIGN)
set(SEVENTY_CPU_OPTIONS -O3)
if(SEVENTY_CPU_JCC_ALIGN)
  list(APPEND SEVENTY_CPU_OPTIONS -Wa,-mbranches-within-32B-boundaries)
endif()
add_library(seventy_cpu SHARED ${CMAKE_CURRENT_SOURCE_DIR}/csrc/cpu/cpu_experts.cpp)
target_compile_options(seventy_cpu PRIVATE ${SEVENTY_CPU_OPTIONS} -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx2
                       -mbmi2 -mfma -mf16c)
target_link_libraries(seventy_cpu PRIVATE pthread)
set_target_properties(seventy_cpu PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
install(TARGETS seventy_cpu LIBRARY DESTINATION seventy/_lib)
add_library(seventy_cpu_avx2 SHARED ${CMAKE_CURRENT_SOURCE_DIR}/csrc/cpu/cpu_experts.cpp)
target_compile_options(seventy_cpu_avx2 PRIVATE ${SEVENTY_CPU_OPTIONS} -mavx2 -mbmi2 -mfma -mf16c)
target_link_libraries(seventy_cpu_avx2 PRIVATE pthread)
set_target_properties(seventy_cpu_avx2 PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
install(TARGETS seventy_cpu_avx2 LIBRARY DESTINATION seventy/_lib)

# Last install step: the glibc check of the wheel (cmake/glibc_check.cmake) against the glibc version of the wheel
# tag in pyproject.toml. It runs in `uv build --wheel` and in source installs.
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml SEVENTY_WHEEL_TAG REGEX "manylinux_[0-9]+_[0-9]+")
if(NOT SEVENTY_WHEEL_TAG MATCHES "manylinux_([0-9]+)_([0-9]+)")
  message(FATAL_ERROR "pyproject.toml has no manylinux wheel tag for the glibc check")
endif()
install(CODE "set(SEVENTY_GLIBC_MAX \"${CMAKE_MATCH_1}.${CMAKE_MATCH_2}\")
set(SEVENTY_OBJDUMP \"${CMAKE_OBJDUMP}\")
set(SEVENTY_SOURCE_DIR \"${CMAKE_CURRENT_SOURCE_DIR}\")")
install(SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/cmake/glibc_check.cmake)
