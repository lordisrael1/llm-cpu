// Tensor: a non-owning view over a block of memory plus shape/type metadata
// (Section 11). Weights are views into the mmapped file; activations are views
// into the preallocated arena. A Tensor never owns or frees its data.
#pragma once

#include <cstdint>

namespace engine {

enum class DType {
    F32,    // float32 activations (ADR-005) and unquantized weights
    Q8_0,   // 8-bit block-quantized weights, fp16 block scale (Phase 7)
    Q4_0,   // 4-bit block-quantized weights, fp16 block scale (Phase 7)
    Q8_0F,  // 8-bit block-quantized, fp32 block scale (ARMv9 paper: no per-block
            // FP16->FP32 conversion in the dot loop; ~5.9% more memory)
    Q6_K,   // 6-bit K-quant (ggml type 14): 256-value super-blocks, per-16 int8
            // scales + fp16 super-scale. Common for token embeddings in GGUFs.
    F16,    // half-precision (ggml type 1)
    Q4_1,   // 4-bit, fp16 scale + fp16 min (ggml type 3): v = d*nibble + m
    Q5_0,   // 5-bit signed (ggml type 6)
    Q5_1,   // 5-bit, fp16 scale + fp16 min (ggml type 7)
    Q4_K,   // 4-bit K-quant (ggml type 12): 256-value super-blocks, 8 sub-blocks
            // with 6-bit scale+min pairs. The mainstream Q4_K_M format.
    Q5_K,   // 5-bit K-quant (ggml type 13): Q4_K + per-value 5th bit
};

// Bytes per element for the dense float type. Quantized types are block-packed
// and sized by the loader, not by this helper.
inline int dtype_size(DType t) {
    switch (t) {
        case DType::F32: return 4;
        default:         return 0;  // block types: size computed from block layout
    }
}

// Up to 4 dimensions, row-major, output-contiguous for weight matrices
// (ADR-011). Shape uses index 0 as the outermost (slowest-varying) dim.
struct Tensor {
    const float* data = nullptr;    // F32 view (null for quantized tensors)
    const uint8_t* qbytes = nullptr;  // packed block bytes (Q8_0/Q4_0)
    DType type = DType::F32;
    int ndim = 0;
    int64_t shape[4] = {0, 0, 0, 0};

    int64_t numel() const {
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }

    // Row length for a 2-D [rows, cols] weight matrix.
    int64_t cols() const { return ndim >= 2 ? shape[ndim - 1] : shape[0]; }
    int64_t rows() const { return ndim >= 2 ? shape[0] : 1; }
};

}  // namespace engine
