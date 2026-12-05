cmake_minimum_required(VERSION 3.14)
project(ollama_layer_sonar C CXX)

# Path to a llama.cpp checkout (cloned next to this file by default).
set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp" CACHE PATH "Path to llama.cpp source")

if (NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "llama.cpp not found at ${LLAMA_CPP_DIR}. "
                        "Run: git clone --depth 1 https://github.com/ggml-org/llama.cpp")
endif()

# Only build the library, not llama.cpp's own tools.
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)

# GPU backends are chosen the usual llama.cpp way, e.g.
#   cmake -B build -DGGML_CUDA=ON      (NVIDIA)
#   cmake -B build -DGGML_METAL=ON     (Apple, on by default on macOS)
#   cmake -B build -DGGML_VULKAN=ON
add_subdirectory(${LLAMA_CPP_DIR} llama.cpp-build EXCLUDE_FROM_ALL)

add_executable(layer_tracer layer_tracer.cpp)
target_link_libraries(layer_tracer PRIVATE llama ggml)
target_compile_features(layer_tracer PRIVATE cxx_std_17)
