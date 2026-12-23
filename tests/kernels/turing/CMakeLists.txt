cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()
if(WIN32 AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()
project(sandstone_turing_parity LANGUAGES C CXX CUDA)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
if(MSVC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
get_filename_component(SANDSTONE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include(${SANDSTONE_ROOT}/cmake/platform.cmake)
enable_testing()
add_executable(turing_nvfp4_repack nvfp4_repack.cpp)
target_include_directories(turing_nvfp4_repack PRIVATE ../../../include)
add_test(NAME turing_nvfp4_repack COMMAND turing_nvfp4_repack)
add_executable(turing_window_parity
  window_parity.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/window_gemm.cu)
target_include_directories(turing_window_parity PRIVATE ${SANDSTONE_ROOT}/include)
add_test(NAME turing_window_parity COMMAND turing_window_parity)
set_tests_properties(turing_window_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_test(NAME turing_f8_head_parity COMMAND turing_window_parity --f8)
set_tests_properties(turing_f8_head_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_test(NAME turing_nvfp4_swiglu_parity COMMAND turing_window_parity --nv4-fused)
set_tests_properties(turing_nvfp4_swiglu_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_gdn_parity gdn_parity.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/gdn_window.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/gdn_commit.cu)
target_include_directories(turing_gdn_parity PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_gdn_parity PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_gdn_parity COMMAND turing_gdn_parity)
set_tests_properties(turing_gdn_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_attention_parity attention_parity.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/gqa_attn.cu)
target_include_directories(turing_attention_parity PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_attention_parity PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_attention_parity COMMAND turing_attention_parity)
set_tests_properties(turing_attention_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_test(NAME turing_attention_int8_parity COMMAND turing_attention_parity --int8)
set_tests_properties(turing_attention_int8_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_test(NAME turing_attention_reject_incomplete_int8 COMMAND turing_attention_parity --reject-incomplete-int8)
set_tests_properties(turing_attention_reject_incomplete_int8 PROPERTIES SKIP_RETURN_CODE 77 WILL_FAIL TRUE LABELS gpu TIMEOUT 30)
add_executable(turing_prepare_parity ../gqa_attn_parity.cpp ../gqa_attn_parity_window.cpp
  ${SANDSTONE_ROOT}/src/kernels/cuda/dense_ops.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/dense_projections.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/gqa_attn.cu)
target_include_directories(turing_prepare_parity PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_prepare_parity PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_prepare_parity COMMAND turing_prepare_parity --prepare-only)
set_tests_properties(turing_prepare_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_dense_parity ../dense_ops_parity.cpp
  ${SANDSTONE_ROOT}/src/kernels/cuda/native_mmvq.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/native_mmvq_mx.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/native_mmvq_wide_q80.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/native_mmvq_wide_kquant.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/dense_ops.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/dense_projections.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/gdn_gates.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/gqa_attn.cu)
target_include_directories(turing_dense_parity PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_dense_parity PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_dense_parity COMMAND turing_dense_parity)
set_tests_properties(turing_dense_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_prompt_parity prompt_parity.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/gdn_prompt.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/gdn_prompt_output.cu)
target_include_directories(turing_prompt_parity PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_prompt_parity PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_prompt_parity COMMAND turing_prompt_parity)
set_tests_properties(turing_prompt_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_fp4_parity ../fp4_dense_tma_test.cpp
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp4_dense.cu
  ${SANDSTONE_ROOT}/src/prefill/fp4_quantize.cu)
target_include_directories(turing_fp4_parity PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_fp4_parity PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_fp4_parity COMMAND turing_fp4_parity)
set_tests_properties(turing_fp4_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_fp4_edges fp4_parity.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp4_dense.cu
  ${SANDSTONE_ROOT}/src/prefill/fp4_quantize.cu)
target_include_directories(turing_fp4_edges PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_fp4_edges PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_fp4_edges COMMAND turing_fp4_edges)
set_tests_properties(turing_fp4_edges PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_fp8_parity ../fp8_gemm_test.cpp
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp8_gemm.cu
  ${SANDSTONE_ROOT}/src/prefill/fp8_quantize.cu)
target_include_directories(turing_fp8_parity PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_fp8_parity PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_fp8_parity COMMAND turing_fp8_parity)
set_tests_properties(turing_fp8_parity PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_fp8_edges fp8_parity.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp8_gemm.cu
  ${SANDSTONE_ROOT}/src/prefill/fp8_quantize.cu)
target_include_directories(turing_fp8_edges PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_fp8_edges PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_fp8_edges COMMAND turing_fp8_edges)
set_tests_properties(turing_fp8_edges PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_ffn_chain ffn_chain.cu
  ${SANDSTONE_ROOT}/src/dense/prompt_ffn.cpp
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp4_dense.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp8_gemm.cu
  ${SANDSTONE_ROOT}/src/prefill/fp4_quantize.cu
  ${SANDSTONE_ROOT}/src/prefill/fp8_quantize.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/dense_ops.cu)
target_include_directories(turing_ffn_chain PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_ffn_chain PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_ffn_chain COMMAND turing_ffn_chain)
set_tests_properties(turing_ffn_chain PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_gdn_chain gdn_chain.cu
  ${SANDSTONE_ROOT}/src/dense/prompt_gdn.cpp
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp4_dense.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp8_gemm.cu
  ${SANDSTONE_ROOT}/src/prefill/fp4_quantize.cu
  ${SANDSTONE_ROOT}/src/prefill/fp8_quantize.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/dense_projections.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/gdn_prompt.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/gdn_prompt_output.cu)
target_include_directories(turing_gdn_chain PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_gdn_chain PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_gdn_chain COMMAND turing_gdn_chain)
set_tests_properties(turing_gdn_chain PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_attn_chain attn_chain.cu
  ${SANDSTONE_ROOT}/src/dense/prompt_attn.cpp
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp4_dense.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/fp8_gemm.cu
  ${SANDSTONE_ROOT}/src/prefill/fp4_quantize.cu
  ${SANDSTONE_ROOT}/src/prefill/fp8_quantize.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/dense_ops.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/gqa_attn.cu)
target_include_directories(turing_attn_chain PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_attn_chain PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_attn_chain COMMAND turing_attn_chain)
set_tests_properties(turing_attn_chain PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)

add_library(turing_mmq_quants STATIC ${SANDSTONE_ROOT}/src/kernels/cpu/ggml/ggml_quants.c)
target_include_directories(turing_mmq_quants PUBLIC ${SANDSTONE_ROOT}/include
  PRIVATE ${SANDSTONE_ROOT}/src/kernels/cpu/ggml)
set_target_properties(turing_mmq_quants PROPERTIES C_STANDARD 11 C_EXTENSIONS ON)
set(_mmq_sources ${SANDSTONE_ROOT}/src/prefill/moe_mmq.cu
  ${SANDSTONE_ROOT}/src/prefill/mmq/mmq_host.cu
  ${SANDSTONE_ROOT}/src/prefill/mmq/quantize.cu)
foreach(_type q2_0 q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k iq1_s iq1_m
    iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 nvfp4)
  list(APPEND _mmq_sources ${SANDSTONE_ROOT}/src/prefill/mmq/instances/mmq_${_type}.cu)
endforeach()
set_property(SOURCE ${_mmq_sources} APPEND PROPERTY COMPILE_OPTIONS "--use_fast_math")
add_library(turing_mmq STATIC ${_mmq_sources}
  ${SANDSTONE_ROOT}/src/prefill/moe_mxfp8.cu
  ${SANDSTONE_ROOT}/src/prefill/mmq/quantize_swiglu.cu
  ${SANDSTONE_ROOT}/src/core/device.cu)
target_include_directories(turing_mmq PUBLIC ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_mmq PRIVATE BASALT_CUDA_CC=75)
target_compile_options(turing_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
target_link_libraries(turing_mmq PUBLIC turing_mmq_quants platform CUDA::cudart)
if(MSVC)
  target_compile_options(turing_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
add_executable(turing_mmq_tiles ../../cuda/prefill_mmq_tiles_test.cpp)
target_link_libraries(turing_mmq_tiles PRIVATE turing_mmq)
add_test(NAME turing_mmq_tiles COMMAND turing_mmq_tiles)
set_tests_properties(turing_mmq_tiles PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 600)
add_executable(turing_mmq_mma mmq_mma_parity.cu)
target_include_directories(turing_mmq_mma PRIVATE ${SANDSTONE_ROOT}/include)
add_test(NAME turing_mmq_mma COMMAND turing_mmq_mma)
set_tests_properties(turing_mmq_mma PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 180)
add_executable(turing_mmq_dense mmq_dense.cu)
target_link_libraries(turing_mmq_dense PRIVATE turing_mmq)
add_test(NAME turing_mmq_dense COMMAND turing_mmq_dense)
set_tests_properties(turing_mmq_dense PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 600)
add_executable(turing_nvfp4_prompt nvfp4_prompt.cu ${SANDSTONE_ROOT}/src/kernels/cuda/turing/nvfp4_prompt.cu)
target_link_libraries(turing_nvfp4_prompt PRIVATE turing_mmq CUDA::cublas)
add_test(NAME turing_nvfp4_prompt COMMAND turing_nvfp4_prompt)
set_tests_properties(turing_nvfp4_prompt PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 600)

add_library(turing_iq STATIC
  ${SANDSTONE_ROOT}/src/kernels/cuda/iq_kernels.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/exl3_kernels.cu)
target_compile_definitions(turing_iq PRIVATE BASALT_CUDA_CC=75)
target_link_libraries(turing_iq PUBLIC turing_mmq_quants)
target_link_libraries(turing_dense_parity PRIVATE turing_iq)
add_executable(turing_nvfp4_blocks nvfp4_blocks.cpp norm_q8.cpp
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/nvfp4_blocks.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/turing/norm_q8.cu
  ${SANDSTONE_ROOT}/src/kernels/cuda/dense_ops.cu)
target_include_directories(turing_nvfp4_blocks PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_nvfp4_blocks PRIVATE BASALT_CUDA_CC=75)
target_link_libraries(turing_nvfp4_blocks PRIVATE turing_iq)
if(MSVC)
  target_compile_options(turing_iq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
  target_compile_options(turing_nvfp4_blocks PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
add_test(NAME turing_nvfp4_blocks COMMAND turing_nvfp4_blocks)
set_tests_properties(turing_nvfp4_blocks PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 600)

add_executable(turing_kv4_decode ../narrow_bf16_parity.cu)
target_include_directories(turing_kv4_decode PRIVATE ${SANDSTONE_ROOT}/include)
target_compile_definitions(turing_kv4_decode PRIVATE BASALT_CUDA_CC=75)
add_test(NAME turing_kv4_decode COMMAND turing_kv4_decode)
set_tests_properties(turing_kv4_decode PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu TIMEOUT 60)

get_property(_turing_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(_turing_target IN LISTS _turing_targets)
  get_target_property(_turing_type ${_turing_target} TYPE)
  if(_turing_type STREQUAL "EXECUTABLE")
    target_link_libraries(${_turing_target} PRIVATE CUDA::cudart)
  endif()
endforeach()
