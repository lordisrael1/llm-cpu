// Block quantization (Section 9). Q8_0 and Q4_0, GGUF-compatible layouts, with
// dequantize-on-the-fly dot products. Blocks are 32 values with one fp16 scale.
//
//   Q8_0 block: fp16 scale (2 B) + 32 int8   = 34 bytes;  v = q * scale
//   Q4_0 block: fp16 scale (2 B) + 16 bytes  = 18 bytes;  v = (nibble-8) * scale
//               byte i holds value i in the low nibble, value i+16 in the high.
#pragma once

#include <cstdint>

namespace engine {

constexpr int QK = 32;                 // block size (values per block)
constexpr int Q8_0_BLOCK_BYTES = 2 + QK;       // 34: fp16 scale + 32 int8
constexpr int Q4_0_BLOCK_BYTES = 2 + QK / 2;   // 18: fp16 scale + 16 packed
constexpr int Q8_0F_BLOCK_BYTES = 4 + QK;      // 36: fp32 scale + 32 int8

// IEEE half -> float. Used for block scales.
float fp16_to_f32(uint16_t h);

// Dot of a quantized weight row (n elements, n % 32 == 0) with a float vector.
// `blocks` points at the row's packed block bytes. Dequantizes on the fly.
float dot_q8_0(const uint8_t* blocks, const float* x, int64_t n);
float dot_q4_0(const uint8_t* blocks, const float* x, int64_t n);
float dot_q8_0f(const uint8_t* blocks, const float* x, int64_t n);  // fp32 scale

}  // namespace engine
