#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill::nvfp4 {

struct CachedWeight {
    const void* weights;
    int outputs, columns;
};

class Context {
public:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    bool reserve(size_t weight_values, int max_columns, int max_tokens, std::string& error);
    bool cache(const std::vector<CachedWeight>& weights, std::string& error);
    bool has_cached(const void* weights) const;
    void product(const void* weights, const void* activations, float* output, int outputs, int columns,
                 int tokens, int ld_output, void* stream);
    void product_cached(const void* weights, const void* activations, float* output, int outputs, int columns,
                        int tokens, int ld_output, void* stream);
    const int* product_unscaled(const void* weights, const void* activations, float* output, int outputs, int columns,
                                int tokens, int ld_output, void* stream);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace basalt::prefill::nvfp4
