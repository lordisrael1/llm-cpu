// Overflow-checked size arithmetic (Section 21). The classic native-parser
// exploit is `count * elem_size` overflowing to a small number; every size
// computation in the loaders goes through these.
#pragma once

#include <cstdint>

namespace engine {

// Returns false on overflow; otherwise writes a*b to `out`.
inline bool checked_mul(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

// Returns false on overflow; otherwise writes a+b to `out`.
inline bool checked_add(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > UINT64_MAX - b) return false;
    *out = a + b;
    return true;
}

}  // namespace engine
