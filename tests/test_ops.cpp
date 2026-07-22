#include "engine/ops.h"
#include "test_framework.h"

#include <vector>

using engine::dot_scalar;

TEST(dot_scalar_basic) {
    std::vector<float> a = {1, 2, 3, 4};
    std::vector<float> b = {5, 6, 7, 8};
    // 1*5 + 2*6 + 3*7 + 4*8 = 5 + 12 + 21 + 32 = 70
    CHECK_CLOSE(dot_scalar(a.data(), b.data(), 4), 70.0, 1e-6);
}

TEST(dot_scalar_empty) {
    CHECK_CLOSE(dot_scalar(nullptr, nullptr, 0), 0.0, 1e-6);
}

TEST(dot_scalar_orthogonal) {
    std::vector<float> a = {1, 0, 1, 0};
    std::vector<float> b = {0, 1, 0, 1};
    CHECK_CLOSE(dot_scalar(a.data(), b.data(), 4), 0.0, 1e-6);
}
