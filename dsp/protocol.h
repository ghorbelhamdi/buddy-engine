// SPDX-License-Identifier: Apache-2.0
// FastRPC buffer ABI based on hexagon-qwen4 (licenses/hexagon-qwen4-MIT.txt).
#pragma once
#include <stddef.h>
#include <stdint.h>

enum {
    BUDDY_Q8_GROUPS=256, BUDDY_Q8_WIDTH=8192, BUDDY_Q8_ROWS=128,
    BUDDY_Q8_TILE=32, BUDDY_Q8_MAX_BATCH=64,
    BUDDY_Q8_METHOD=0x02020100u // method 2, two input buffers and one output
};
typedef union {
    struct {void *ptr; size_t len;} buffer;
    uint64_t handle;
} BuddyRpcArg;

// Rows in groups of 32. Each 128-byte vector contains four consecutive
// weights per output lane. The final vector holds GGUF scales as floats.
typedef struct {
    uint8_t bytes[8][32][4];
    float scale[32];
} BuddyQ8Tile;

typedef struct {
    int8_t bytes[32];
    int32_t correction;
    float scale;
} BuddyQ8Input;
