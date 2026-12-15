#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
set -- -std=c++20 -O3 -Wall -Wextra -Wpedantic -pthread
if [ "${VULKAN:-0}" = 1 ]; then set -- "$@" -DBUDDY_VULKAN; fi
if [ "${DOTPROD:-0}" = 1 ]; then
    set -- "$@" -march=armv8.2-a+dotprod
fi
if [ "${SERVER:-0}" = 1 ]; then
    "${CXX:-c++}" "$@" -O1 -c vendor/httplib.cpp -o build/httplib.o
    "${CXX:-c++}" "$@" -O1 -c src/http.cpp -o build/http.o
    "${CXX:-c++}" "$@" -DBUDDY_SERVER src/main.cpp build/http.o build/httplib.o -ldl -o build/buddy-engine
else
    "${CXX:-c++}" "$@" src/main.cpp -ldl -o build/buddy-engine
fi
"${CXX:-c++}" "$@" src/convert.cpp -o build/buddy-convert
