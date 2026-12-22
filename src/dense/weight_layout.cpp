#include "internal.hpp"
#include "basalt/kernels/nvfp4_blocks.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <algorithm>
#include <limits>
#include <map>

namespace basalt::dense {

bool prepare_weight_layout(Model& m, std::string& err) {
    if constexpr (kernels::nvfp4b::available) {
        if (m.g.moe_experts > 0) return true;
        std::map<const void*, std::pair<int64_t, int64_t>> converted;
        auto convert = [&](Linear& linear) {
            if (!linear.w || linear.type != kTypeNvfp4Planes) return true;
            if (!kernels::nvfp4p::fits(linear.rows, linear.cols) || linear.cols % 256 != 0 ||
                linear.rows > std::numeric_limits<int>::max() || linear.cols > std::numeric_limits<int>::max()) {
                err = m.o.arch + ": unsupported NVFP4 block matrix dimensions";
                return false;
            }
            const auto shape = std::pair{linear.rows, linear.cols};
            const auto [it, inserted] = converted.emplace(linear.w, shape);
            if (!inserted && it->second != shape) {
                err = m.o.arch + ": aliased NVFP4 matrices have different dimensions";
                return false;
            }
            if (inserted && linear.nvfp4_base < 0) {
                const size_t bytes = kernels::nvfp4p::bytes(linear.rows, linear.cols);
                m.layout_tmp = std::max(m.layout_tmp, bytes);
                void* weights = const_cast<void*>(linear.w);
                const int64_t rows = linear.rows, columns = linear.cols;
                m.layout_steps.push_back([=](void* scratch) {
                    if (cudaMemcpy(scratch, weights, bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
                    kernels::nvfp4p::to_blocks(scratch, rows, columns, weights, nullptr);
                    return cudaDeviceSynchronize() == cudaSuccess;
                });
            }
            linear.type = kTypeNvfp4Blocks;
            return true;
        };
        if (!convert(m.w.head)) return false;
        for (Layer& layer : m.w.layers) {
            for (Linear* linear : {&layer.qkv, &layer.z, &layer.out, &layer.q, &layer.k, &layer.v, &layer.o,
                                   &layer.gate, &layer.up, &layer.down}) {
                if (!convert(*linear)) return false;
            }
        }
    }
    return true;
}

} // namespace basalt::dense
