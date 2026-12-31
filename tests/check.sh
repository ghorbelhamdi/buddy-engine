#!/bin/sh
# Small-format and arithmetic tests, no model files required.
set -eu
cd "$(dirname "$0")/.."
set -- -std=c++20 -O3 -Wall -Wextra -Wpedantic -pthread
if [ "${VULKAN:-0}" = 1 ]; then set -- "$@" -DBUDDY_VULKAN; fi
if [ "${DOTPROD:-0}" = 1 ]; then set -- "$@" -march=armv8.2-a+dotprod; fi
for name in packed projections project_blocks benchmark cache context mtp prefix thermal sample_test lookup; do
    "${CXX:-c++}" "$@" "tests/$name.cpp" -ldl -o "build/$name"
done
if [ "${DOTPROD:-0}" = 1 ]; then
    "${CXX:-c++}" "$@" -fno-strict-aliasing tests/hexagon.cpp -ldl -o build/hexagon
    "${CXX:-c++}" "$@" tests/gguf_dot.cpp -ldl -o build/gguf_dot
    "${CXX:-c++}" "$@" tests/pairs.cpp -ldl -o build/pairs
fi
if [ "${VULKAN:-0}" = 1 ]; then
    "${CXX:-c++}" "$@" tests/vulkan_output.cpp -ldl -o build/vulkan_output
    "${CXX:-c++}" "$@" tests/prompt_inputs.cpp -ldl -o build/prompt_inputs
    "${CXX:-c++}" "$@" tests/gpu_overlay_test.cpp -ldl -o build/gpu_overlay_test
    "${CXX:-c++}" "$@" tests/gpu_mcpm.cpp -ldl -o build/gpu_mcpm
fi
build/packed
build/project_blocks
build/context
build/thermal
build/sample_test
if [ "${VULKAN:-0}" = 1 ]; then build/prompt_inputs; fi
build/lookup
python3 tests/format.py
if [ "${SERVER:-0}" = 1 ]; then
    "${CXX:-c++}" "$@" -O1 tests/api.cpp build/http.o build/httplib.o -ldl -o build/api
    python3 tests/server.py
fi
"${CXX:-c++}" "$@" -O1 tests/mcpm.cpp -ldl -o build/mcpm
python3 tests/mcpm.py
