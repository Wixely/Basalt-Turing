// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// The build sets BASALT_CUDA_CC (cmake/target_arch.cmake) from CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check
// reads these names, so no file spells the number.
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// The compute capability's instruction-set name, for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// The compute capability as major.minor, for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

}  // namespace basalt::core
