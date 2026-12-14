#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>

inline void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <typename T> struct DeviceBuffer {
    T *p = nullptr;
    size_t count;
    explicit DeviceBuffer(size_t n) : count(n) { cuda_check(cudaMalloc(&p, n * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(p); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    void put(const std::vector<T> &data) {
        if (data.size() > count)
            std::abort();
        cuda_check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> data(count);
        cuda_check(cudaMemcpy(data.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
        return data;
    }
};
inline bool turing_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return false;
    cudaDeviceProp p{};
    cuda_check(cudaGetDeviceProperties(&p, 0));
    std::printf("device=%s capability=%d.%d\n", p.name, p.major, p.minor);
    return p.major == 7 && p.minor == 5;
}
