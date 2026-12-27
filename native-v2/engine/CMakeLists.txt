# ==============================================================================
# WIZZA ENGINE v2.3 — HYPERCORE (Qwen4-35B-A3B · Pure NVIDIA CUDA Multi-Series)
# ==============================================================================
# 100% Pure Wizza build targeting Qwen4-35B-A3B (q4_lite) on NVIDIA CUDA
# Turing (sm_75), Ampere (sm_80/sm_86), Ada (sm_89), Hopper (sm_90),
# and Blackwell (sm_120/sm_121 + PTX) with x86 AVX2 / AVX-512 hybrid CPU expert pool.
# ==============================================================================
cmake_minimum_required(VERSION 3.24)
project(wizza VERSION 2.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- Model Geometry: q4_lite (Qwen4-35B-A3B 40L) | flash_next (Qwen3.8-Flash-Next 48L) ---
set(WIZZA_GEOMETRY "q4_lite" CACHE STRING "Target model geometry header name (q4_lite or flash_next)")
set(_wizza_geo_header "${CMAKE_CURRENT_SOURCE_DIR}/include/wizza/core/geometries/${WIZZA_GEOMETRY}.hpp")
if(NOT EXISTS "${_wizza_geo_header}")
  message(FATAL_ERROR "Wizza: unknown WIZZA_GEOMETRY='${WIZZA_GEOMETRY}' (missing ${_wizza_geo_header})")
endif()
set(_wizza_geo_out "${CMAKE_BINARY_DIR}/wizza_geometry")
file(MAKE_DIRECTORY "${_wizza_geo_out}/wizza/core")
file(WRITE "${_wizza_geo_out}/wizza/core/geometry_selected.hpp.tmp"
     "// Wizza Engine v2.0 — ${WIZZA_GEOMETRY} geometry\n#pragma once\n#include \"${_wizza_geo_header}\"\n")
configure_file("${_wizza_geo_out}/wizza/core/geometry_selected.hpp.tmp"
               "${_wizza_geo_out}/wizza/core/geometry_selected.hpp" COPYONLY)
include_directories(BEFORE "${_wizza_geo_out}")
message(STATUS "Wizza: target model geometry = ${WIZZA_GEOMETRY}")

# ---- Opt-in HIP (AMD wave32, gfx1201 default). OFF keeps the CUDA default below unchanged.
set(WIZZA_HOST_X86 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
  set(WIZZA_HOST_X86 TRUE)
endif()

option(WIZZA_ENABLE_HIP "Build the HIP targets for wave32 AMD GPUs (gfx1201, gfx1100)" OFF)
if(WIZZA_ENABLE_HIP)
  include(cmake/wizza_hip_backend.cmake)
  set(_wizza_gpu_runtime_target wizza_hip_runtime)
  set(_wizza_blas_targets roc::hipblas)
  if(WIZZA_HIPBLASLT_AVAILABLE)
    list(APPEND _wizza_blas_targets roc::hipblaslt)
  endif()
  set(_wizza_gpu_include_directories "${CMAKE_CURRENT_SOURCE_DIR}/include/wizza/hip_compat")
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${_wizza_gpu_include_directories})
  find_package(Threads REQUIRED)
  message(STATUS "Wizza: HIP enabled, arch ${WIZZA_HIP_ARCHS}")
  add_compile_definitions(
    WIZZA_VERSION="${PROJECT_VERSION}"
    WIZZA_VERIFY_MAX_T=8
    WIZZA_Q6K_EXPERTS=1
  )
else()
# ---- NVIDIA CUDA Multi-Series Toolchain (Turing -> Blackwell + DGX Spark GB10)
if(MSVC AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()
if(WIZZA_GEOMETRY STREQUAL "flash_next" AND
   (CMAKE_CUDA_ARCHITECTURES STREQUAL "flash-auto" OR
    (NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})))
  # Query the selected compiler before CUDA language initialization. CUDA 12
  # and 13 expose different Blackwell targets. Explicit cross-builds win.
  set(_flash_nvcc "${CMAKE_CUDA_COMPILER}")
  if(NOT _flash_nvcc)
    set(_flash_nvcc "$ENV{CUDACXX}")
  endif()
  if(NOT _flash_nvcc)
    unset(_flash_nvcc)
    find_program(_flash_nvcc NAMES nvcc REQUIRED)
  endif()
  execute_process(COMMAND "${_flash_nvcc}" --list-gpu-code
                  OUTPUT_VARIABLE _flash_codes COMMAND_ERROR_IS_FATAL ANY)
  string(REGEX MATCHALL "sm_[0-9]+[a-z]*" _flash_codes "${_flash_codes}")
  set(_flash_archs)
  foreach(_sm 75 80 86 87 89 90 100 101 103 110 120 121)
    if("sm_${_sm}" IN_LIST _flash_codes)
      list(APPEND _flash_archs "${_sm}-real")
      set(_last_sm "${_sm}")
    endif()
  endforeach()
  if(NOT _flash_archs)
    message(FATAL_ERROR "No supported Flash Next targets found on this CUDA toolkit")
  endif()
  list(APPEND _flash_archs "${_last_sm}-virtual")
  set(CMAKE_CUDA_ARCHITECTURES "${_flash_archs}" CACHE STRING "Flash Next NVIDIA architectures" FORCE)
elseif(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;100-real;120-real;121-real;121-virtual" CACHE STRING "NVIDIA CUDA architectures (RTX 20/30/40/50 + A100/H100/B200 + DGX Spark GB10)")
endif()

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

message(STATUS "Wizza: NVIDIA CUDA ${CMAKE_CUDA_COMPILER_VERSION} · arches=${CMAKE_CUDA_ARCHITECTURES}")

add_compile_definitions(
  WIZZA_VERSION="${PROJECT_VERSION}"
  WIZZA_VERIFY_MAX_T=8
  WIZZA_Q6K_EXPERTS=1
)

if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

set(_wizza_blas_targets CUDA::cublas)
if(TARGET CUDA::cublasLt AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
  list(APPEND _wizza_blas_targets CUDA::cublasLt)
  add_compile_definitions(WIZZA_CUBLASLT_MXFP8=1)
endif()
  set(_wizza_gpu_runtime_target CUDA::cudart)
  set(_wizza_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

# ---- Compiler Warning & Artifact Interfaces ----------------------------------
add_library(wizza_warnings INTERFACE)
target_compile_options(wizza_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall;-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
)

add_library(wizza_artifact INTERFACE)
target_include_directories(wizza_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(wizza_artifact INTERFACE wizza_warnings)

# ---- 1. wizza_quant (x86 AVX/AVX2/AVX-512 + ARM64 Grace/NEON Quant Layer) ----
set(_wizza_quant_srcs
  src/quant/types.cpp
  src/quant/isa.cpp
  src/quant/dispatch.cpp
  src/quant/selfcheck.cpp
  src/quant/act_ref.cpp
  src/quant/dot_generic.cpp
  src/quant/dequant.cpp
  src/quant/sk_dispatch.cpp
  src/quant/sk_codecs_base.cpp
)
if(WIZZA_HOST_X86)
  list(APPEND _wizza_quant_srcs
    src/quant/x86/dot_avx.cpp
    src/quant/x86/act_avx.cpp
    src/quant/x86/dot_avx2.cpp
    src/quant/x86/act_avx2.cpp
    src/quant/x86/dot_avx512.cpp
    src/quant/x86/act_avx512.cpp
    src/quant/x86/sk_codecs_avx2.cpp
    src/quant/x86/sk_codecs_avx512.cpp
  )
endif()
add_library(wizza_quant STATIC ${_wizza_quant_srcs})
target_include_directories(wizza_quant PUBLIC include PRIVATE src/quant)
if(WIZZA_HOST_X86)
  target_compile_definitions(wizza_quant PRIVATE WIZZA_QUANT_X86_TIERS=1 WIZZA_SK_X86_TIERS=1)
endif()

if(WIZZA_HOST_X86)
  if(MSVC)
    set_source_files_properties(src/quant/x86/dot_avx.cpp src/quant/x86/act_avx.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    set_source_files_properties(src/quant/x86/dot_avx2.cpp src/quant/x86/act_avx2.cpp src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/quant/x86/dot_avx512.cpp src/quant/x86/act_avx512.cpp src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(src/quant/dot_generic.cpp src/quant/act_ref.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    set_source_files_properties(src/quant/sk_codecs_base.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
    set_source_files_properties(src/quant/x86/dot_avx.cpp src/quant/x86/act_avx.cpp PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
    set_source_files_properties(src/quant/x86/dot_avx2.cpp src/quant/x86/act_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=fast")
    set_source_files_properties(src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(src/quant/x86/dot_avx512.cpp src/quant/x86/act_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")
    set_source_files_properties(src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()

# ---- 2. wizza_spec (Speculative Decoding Policy & Suffix Drafter) -----------
add_library(wizza_spec STATIC
  src/spec/suffix_drafter.cpp
  src/spec/controller.cpp
  src/spec/draft_policy.cpp
  src/spec/draft_source.cpp
)
target_include_directories(wizza_spec PUBLIC include)

# ---- 3. wizza_kernels_cpu (Hybrid x86 AVX2/AVX-512 & ARM64 Grace Pool) -------
set(_wizza_cpu_srcs
  src/kernels/cpu/pool.cpp
  src/kernels/cpu/expert_layout.cpp
  src/kernels/cpu/hadamard.cpp
  src/kernels/cpu/native_expert.cpp
  src/kernels/cpu/tq_cpu.cpp
)
if(WIZZA_HOST_X86)
  list(APPEND _wizza_cpu_srcs
    src/kernels/cpu/expert.cpp
    src/kernels/cpu/q2_avx2.cpp
    src/kernels/cpu/iq_avx512.cpp
    src/kernels/cpu/iq_avx2.cpp
    src/kernels/cpu/iq_avx1.cpp
    src/kernels/cpu/kq_avx512.cpp
    src/kernels/cpu/kq_avx2.cpp
    src/kernels/cpu/kq_dots_avx2.cpp
    src/kernels/cpu/kq_avx1.cpp
    src/kernels/cpu/q2_avx1.cpp
    src/kernels/cpu/nvfp4_avx512.cpp
    src/kernels/cpu/nvfp4_avx2.cpp
    src/kernels/cpu/tq_avx2.cpp
    src/kernels/cpu/tq_avx512.cpp
  )
else()
  list(APPEND _wizza_cpu_srcs
    src/kernels/cpu/arm64_stubs.cpp
  )
endif()
add_library(wizza_kernels_cpu STATIC ${_wizza_cpu_srcs})
target_include_directories(wizza_kernels_cpu PUBLIC include PRIVATE third_party/ggml)
target_compile_definitions(wizza_kernels_cpu PUBLIC WIZZA_NATIVE_EXPERTS=1 WIZZA_OWN_CPU_QUANT=1)
target_link_libraries(wizza_kernels_cpu PUBLIC wizza_quant Threads::Threads)

if(WIZZA_HOST_X86)
  include(CheckCXXSourceCompiles)
  if(MSVC)
    set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
  else()
    set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
  endif()
  check_cxx_source_compiles([=[
  #include <immintrin.h>
  #if defined(__GNUC__) || defined(__clang__)
  __attribute__((target("avxvnni")))
  #endif
  static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
  int main() {
      volatile int x = 1;
      return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
  }
  ]=] WIZZA_HAVE_AVXVNNI_INTRINSICS)
  unset(CMAKE_REQUIRED_FLAGS)
  if(WIZZA_HAVE_AVXVNNI_INTRINSICS)
    set(_wizza_avxvnni WIZZA_AVXVNNI=1)
  else()
    set(_wizza_avxvnni WIZZA_AVXVNNI=0)
  endif()
  set_property(SOURCE src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_wizza_avxvnni})

  if(MSVC)
    set_source_files_properties(
      src/kernels/cpu/expert.cpp src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/kq_avx512.cpp
      src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/tq_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(
      src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx2.cpp
      src/kernels/cpu/kq_dots_avx2.cpp src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/tq_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(
      src/kernels/cpu/q2_avx1.cpp src/kernels/cpu/iq_avx1.cpp src/kernels/cpu/kq_avx1.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  else()
    set_source_files_properties(
      src/kernels/cpu/expert.cpp src/kernels/cpu/kq_avx512.cpp src/kernels/cpu/tq_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
    set_source_files_properties(
      src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mbmi2;-mf16c;-mfma")
    set_source_files_properties(
      src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx2.cpp
      src/kernels/cpu/kq_dots_avx2.cpp src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/tq_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(
      src/kernels/cpu/q2_avx1.cpp src/kernels/cpu/iq_avx1.cpp src/kernels/cpu/kq_avx1.cpp
      PROPERTIES COMPILE_OPTIONS "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  endif()
endif()

# ---- 4. wizza_core (Device Runtime, 2MB Large-Page Pinned Arena, Graphs) ----
add_library(wizza_core STATIC
  src/core/device.cu
  src/core/pinned.cu
  src/core/graph.cpp
  src/core/weights.cpp
  src/core/layout.cpp
  src/platform/memory.cpp
  src/platform/io_priority.cpp
)
target_include_directories(wizza_core PUBLIC include)
target_compile_definitions(wizza_core PUBLIC WIZZA_HAVE_DFLASH2=1)
target_link_libraries(wizza_core PUBLIC wizza_warnings ${_wizza_gpu_runtime_target} ${CMAKE_DL_LIBS})

# ---- 5. wizza_pf_fp4 (Optional CUDA 13.0+ Blackwell FP4 Kernels / Stubs) ----
set(_wizza_fp4_archs)
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "(a|-.*$)" "" _base "${_a}")
    if(_base STREQUAL "100")
      list(APPEND _wizza_fp4_archs 100a-real)
    elseif(_base STREQUAL "120")
      list(APPEND _wizza_fp4_archs 120a-real)
    elseif(_base STREQUAL "121")
      list(APPEND _wizza_fp4_archs 121a-real)
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _wizza_fp4_archs)
endif()

if(_wizza_fp4_archs AND NOT WIZZA_ENABLE_HIP)
  add_library(wizza_pf_fp4 STATIC
    src/prefill/moe_fp4_tc.cu
    src/prefill/dense_fp4_tc.cu
    src/prefill/moe_fp8_mxf_tc.cu
    src/kernels/cuda/nvfp4_decode_sm120.cu
  )
  set_target_properties(wizza_pf_fp4 PROPERTIES CUDA_ARCHITECTURES "${_wizza_fp4_archs}")
  target_compile_options(wizza_pf_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  if(MSVC)
    target_compile_options(wizza_pf_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
  endif()
else()
  add_library(wizza_pf_fp4 STATIC
    src/prefill/moe_fp4_tc_absent.cpp
    src/prefill/dense_fp4_tc_absent.cpp
    src/prefill/moe_fp8_mxf_tc_absent.cpp
    src/kernels/cuda/nvfp4_decode_sm120_absent.cpp
  )
endif()
target_include_directories(wizza_pf_fp4 PUBLIC include PRIVATE third_party/ggml)
target_link_libraries(wizza_pf_fp4 PUBLIC wizza_quant ${_wizza_gpu_runtime_target})

# ---- 6. wizza_kernels (Qwen4-35B-A3B Native NVIDIA CUDA Kernels) ------------
add_library(wizza_kernels STATIC
  src/kernels/cuda/bf16_gemv.cu
  src/kernels/cuda/cvec.cu
  src/kernels/cuda/dense_i8_tc.cu
  src/kernels/cuda/dequant_bf16.cu
  src/kernels/cuda/dequant_s2.cu
  src/kernels/cuda/dflash2.cu
  src/kernels/cuda/elementwise.cu
  src/kernels/cuda/fused_gdn.cu
  src/kernels/cuda/fused_gr.cu
  src/kernels/cuda/gdn.cu
  src/kernels/cuda/gr.cu
  src/kernels/cuda/iq_kernels.cu
  src/kernels/cuda/kv_q4.cu
  src/kernels/cuda/kv_q8.cu
  src/kernels/cuda/kv_stream.cu
  src/kernels/cuda/megakernel_gdn.cu
  src/kernels/cuda/native_bf16.cu
  src/kernels/cuda/native_flash_attn.cu
  src/kernels/cuda/native_gdn.cu
  src/kernels/cuda/native_gdn_preprocess.cu
  src/kernels/cuda/native_gr_norm.cu
  src/kernels/cuda/native_gr_postops.cu
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/native_moe.cu
  src/kernels/cuda/native_ple_postops.cu
  src/kernels/cuda/native_qsa.cu
  src/kernels/cuda/native_qsa_indexer.cu
  src/kernels/cuda/native_qsa_score.cu
  src/kernels/cuda/native_rope.cu
  src/kernels/cuda/native_router.cu
  src/kernels/cuda/ple.cu
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/qsa_decode_attn.cu
  src/kernels/cuda/qsa_pattn.cu
  src/kernels/cuda/qsa_prompt_attn.cu
  src/kernels/cuda/qsa_select.cu
  src/kernels/cuda/quantize_act.cu
  src/kernels/cuda/rdna_gr.cu
  src/kernels/cuda/rdna_mmvq.cu
  src/kernels/cuda/rope.cu
  src/kernels/cuda/route_prior.cu
  src/kernels/cuda/router_top10.cu
  src/kernels/cuda/s2_expert_grouped.cu
  src/kernels/cuda/s2_gemv.cu
  src/kernels/cuda/s2_gemv_fast.cu
  src/kernels/cuda/s2_gemv_q8.cu
  src/kernels/cuda/s2_gemv_quads.cu
  src/kernels/cuda/s_gemv.cu
  src/kernels/cuda/s_gemv_pair.cu
  src/kernels/cuda/sampler.cu
  src/kernels/cuda/shared_expert.cu
  src/kernels/cuda/verify_kernels.cu
  src/kernels/cuda/vhead_bitplane.cu
  src/kernels/ngram.cpp
  src/ngram/ple_reader.cpp
  src/platform/direct_file.cpp
)
if(WIZZA_ENABLE_HIP)
  target_sources(wizza_kernels PRIVATE
    src/kernels/hip/hip_unsloth_wmma.cu
    src/kernels/hip/hip_unsloth_dp4a.cu)
  # FMA contraction changes the Q8_K tie rounding and the embedding gather.
  set_source_files_properties(
    src/kernels/cuda/elementwise.cu
    src/kernels/cuda/quantize_act.cu
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
target_include_directories(wizza_kernels PRIVATE third_party/ggml)
target_link_libraries(wizza_kernels PUBLIC wizza_core wizza_artifact wizza_pf_fp4)

if(WIZZA_HOST_X86)
  if(MSVC)
    set_source_files_properties(src/kernels/ngram.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/kernels/ngram.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  endif()
endif()

if(NOT WIZZA_ENABLE_HIP)
set_source_files_properties(
  src/kernels/cuda/native_mmvq.cu
  src/kernels/cuda/native_bf16.cu
  src/kernels/cuda/native_gr_norm.cu
  src/kernels/cuda/native_moe.cu
  src/kernels/cuda/native_gdn.cu
  src/kernels/cuda/native_gr_postops.cu
  src/kernels/cuda/native_router.cu
  src/kernels/cuda/native_gdn_preprocess.cu
  src/kernels/cuda/native_qsa.cu
  src/kernels/cuda/native_rope.cu
  src/kernels/cuda/native_ple_postops.cu
  src/kernels/cuda/native_flash_attn.cu
  src/kernels/cuda/native_qsa_indexer.cu
  src/kernels/cuda/native_qsa_score.cu
  PROPERTIES COMPILE_OPTIONS "--use_fast_math"
)
endif()

# ---- 7. wizza_engine (Session, Expert Cache, Verify, MTP, DFlash2, ConvCache)
add_library(wizza_engine STATIC
  src/core/layer.cpp
  src/core/session.cpp
  src/core/expert_source.cpp
  src/core/remote_experts.cpp
  src/core/remote_expert_opt.cu
  src/core/expert_cache.cpp
  src/core/native_head.cpp
  src/core/native_dense.cpp
  src/core/verify.cpp
  src/core/mtp.cpp
  src/core/dflash2.cpp
  src/core/conversation_snapshot.cpp
  src/core/conversation_state.cpp
  src/core/conversation_memory.cpp
  src/core/conversation_file.cpp
  src/core/peer_experts.cpp
  src/core/arch_defaults.cpp
  src/core/nv_defaults.cpp
  src/core/vmm.cpp
)
target_include_directories(wizza_engine PUBLIC include)
target_link_libraries(wizza_engine PUBLIC wizza_core wizza_kernels wizza_kernels_cpu ${_wizza_gpu_runtime_target})

# ---- 8. wizza_pf_own + wizza_prefill (Fused Qwen4-35B-A3B Prompt Kernels) ---
# Pascal and earlier have a 4 KiB kernel argument limit even with new nvcc.
# Only the optional wide prefill entry exceeds it. Maxwell also lacks system
# atomics required for the mapped GDN watchdog, so use the regular GDN path.
foreach(_sm IN LISTS CMAKE_CUDA_ARCHITECTURES)
  if(_sm MATCHES "^[56][0-9](-|$)")
    set_property(SOURCE src/prefill/moe_fused_iq.cu APPEND PROPERTY
                 COMPILE_DEFINITIONS WIZZA_PF_SMALL_PARAMS=1)
  endif()
  if(_sm MATCHES "^5[0-9](-|$)")
    set_property(SOURCE src/kernels/cuda/megakernel_gdn.cu APPEND PROPERTY
                 COMPILE_DEFINITIONS WIZZA_NO_MK_SYSTEM_ATOMICS=1)
  endif()
endforeach()
add_library(wizza_pf_own STATIC
  src/prefill/moe_fused.cu
  src/prefill/moe_fused_iq.cu
  src/prefill/moe_helpers.cu
  src/prefill/mmq_absent.cpp)
if(WIZZA_ENABLE_HIP)
  target_sources(wizza_pf_own PRIVATE src/prefill/moe_f16_kq.cu src/prefill/moe_p1a.cu)
endif()
target_include_directories(wizza_pf_own PUBLIC include PRIVATE third_party/ggml)
if(NOT WIZZA_ENABLE_HIP)
  target_compile_options(wizza_pf_own PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
endif()
if(WIZZA_ENABLE_HIP)
  target_compile_definitions(wizza_pf_own PRIVATE GGML_USE_HIP=1)
endif()
if(MSVC)
  target_compile_options(wizza_pf_own PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
endif()
target_link_libraries(wizza_pf_own PUBLIC wizza_pf_fp4 wizza_quant ${_wizza_gpu_runtime_target})
if(NOT WIZZA_ENABLE_HIP AND TARGET CUDA::cuda_driver)
  target_link_libraries(wizza_pf_own PUBLIC CUDA::cuda_driver)
endif()

add_library(wizza_prefill STATIC
  src/prefill/gemm.cu
  src/prefill/kernels.cu
  src/prefill/prefill.cpp)
if(NOT WIZZA_ENABLE_HIP)
  target_sources(wizza_prefill PRIVATE src/prefill/gdn_chunk.cu)
endif()
if(WIZZA_ENABLE_HIP)
  target_sources(wizza_prefill PRIVATE src/prefill/wmma_gemm.cu)
endif()
if(WIZZA_ENABLE_HIP AND WIZZA_ROCBLAS_AVAILABLE)
  target_link_libraries(wizza_prefill PUBLIC roc::rocblas)
endif()
target_include_directories(wizza_prefill PUBLIC include ${_wizza_gpu_include_directories})
if(WIZZA_ENABLE_HIP AND WIZZA_HIPBLASLT_AVAILABLE)
  target_compile_definitions(wizza_prefill PRIVATE WIZZA_HIPBLASLT_AVAILABLE=1)
endif()
if(WIZZA_ENABLE_HIP AND WIZZA_ROCBLAS_AVAILABLE)
  target_compile_definitions(wizza_prefill PRIVATE WIZZA_ROCBLAS_AVAILABLE=1)
endif()
target_compile_definitions(wizza_prefill PUBLIC WIZZA_PREFILL_FUSED=1)
target_link_libraries(wizza_prefill PUBLIC wizza_engine wizza_pf_own ${_wizza_blas_targets} ${_wizza_gpu_runtime_target})

# ---- 9. wizza-engine.exe (Qwen4-35B-A3B Native Inference Binary) ------------
add_executable(wizza src/program/generate.cpp)
if(WIZZA_GEOMETRY STREQUAL "q4_lite" AND NOT WIZZA_ENABLE_HIP)
  target_sources(wizza PRIVATE src/program/rtx_tune.cpp)
  target_compile_definitions(wizza PRIVATE WIZZA_RTX_TUNE=1)
endif()
set_target_properties(wizza PROPERTIES OUTPUT_NAME "wizza-engine")
if(MSVC)
  target_sources(wizza PRIVATE cmake/wizza-utf8.manifest)
endif()
target_include_directories(wizza PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(wizza PRIVATE wizza_engine wizza_prefill wizza_spec ${_wizza_gpu_runtime_target})

# Optional GPU regression test. Keep it out of normal release builds.
if(WIZZA_GEOMETRY STREQUAL "flash_next")
  add_executable(check_flashnext_cuda EXCLUDE_FROM_ALL tests/flashnext_cuda.cpp)
  target_include_directories(check_flashnext_cuda PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(check_flashnext_cuda PRIVATE wizza_engine wizza_prefill wizza_spec ${_wizza_gpu_runtime_target})
endif()

if(WIZZA_GEOMETRY MATCHES "^(q4_lite|flash_next)$")
  add_executable(check_expert_cuda EXCLUDE_FROM_ALL tests/flashnext_cuda.cpp)
  target_include_directories(check_expert_cuda PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(check_expert_cuda PRIVATE wizza_engine wizza_prefill wizza_spec ${_wizza_gpu_runtime_target})
  add_executable(check_mixed_cuda EXCLUDE_FROM_ALL tests/mixed_cuda.cpp)
  target_include_directories(check_mixed_cuda PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(check_mixed_cuda PRIVATE wizza_engine wizza_prefill wizza_spec ${_wizza_gpu_runtime_target})
endif()
