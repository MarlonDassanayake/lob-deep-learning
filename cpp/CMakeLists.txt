cmake_minimum_required(VERSION 3.20)
project(lobdl_cpp CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Path to the limit-order-book engine checkout (repo root).
set(LOB_ENGINE_DIR "" CACHE PATH "Path to the limit-order-book engine repo")
if(NOT LOB_ENGINE_DIR)
  message(FATAL_ERROR "Pass -DLOB_ENGINE_DIR=/path/to/limit-order-book")
endif()

# ---- snapshot dumper (no external deps) ----
add_executable(dump_snapshots dump_snapshots.cpp)
target_include_directories(dump_snapshots PRIVATE ${LOB_ENGINE_DIR}/include)

# ---- live inference hook (LibTorch, from the pip torch wheel) ----
# Preferred: find_package(Torch) via
#   -DCMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
# Fallback: a CUDA-build wheel on a machine without CUDA libs makes
# find_package fail even though CPU inference works fine — in that case we
# link libtorch_cpu/libc10 from the wheel directly.
find_package(Torch QUIET)
if(NOT Torch_FOUND)
  execute_process(
    COMMAND python3 -c "import torch, pathlib; print(pathlib.Path(torch.__file__).parent)"
    OUTPUT_VARIABLE TORCH_PKG_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE TORCH_QUERY_RC)
  if(TORCH_QUERY_RC EQUAL 0 AND EXISTS "${TORCH_PKG_DIR}/lib")
    message(STATUS "find_package(Torch) failed; linking wheel libs at ${TORCH_PKG_DIR}")
    set(TORCH_MANUAL TRUE)
  endif()
endif()

if(Torch_FOUND OR TORCH_MANUAL)
  add_executable(run_live_inference lob_inference/run_live_inference.cpp)
  target_include_directories(run_live_inference PRIVATE
      ${LOB_ENGINE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/lob_inference)
  if(Torch_FOUND)
    target_link_libraries(run_live_inference PRIVATE ${TORCH_LIBRARIES})
    target_compile_options(run_live_inference PRIVATE ${TORCH_CXX_FLAGS})
  else()
    target_include_directories(run_live_inference PRIVATE
        ${TORCH_PKG_DIR}/include ${TORCH_PKG_DIR}/include/torch/csrc/api/include)
    target_link_directories(run_live_inference PRIVATE ${TORCH_PKG_DIR}/lib)
    target_link_libraries(run_live_inference PRIVATE torch_cpu c10 torch)
    set_target_properties(run_live_inference PROPERTIES
        BUILD_RPATH ${TORCH_PKG_DIR}/lib
        INSTALL_RPATH ${TORCH_PKG_DIR}/lib)
  endif()
else()
  message(WARNING "LibTorch not found - building dump_snapshots only. "
                  "pip install torch, or set CMAKE_PREFIX_PATH to torch.utils.cmake_prefix_path.")
endif()
