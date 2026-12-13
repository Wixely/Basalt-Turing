#pragma once
#include <cstdint>
namespace basalt::dense {
struct PromptMatrix {
    const void *w;
    const float *scale;
    int64_t rows, cols;
};
} // namespace basalt::dense
