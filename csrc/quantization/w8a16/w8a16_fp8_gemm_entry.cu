//
// W8A16 Block-Scaled FP8 GEMM — Entry point (v0.16.0 compatible)
//

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "w8a16_fp8_gemm_sm100.cuh"

namespace vllm::w8a16 {

void cutlass_w8a16_fp8_mm(
    torch::Tensor& out,
    torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& b_scales,
    int64_t group_size
) {
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2,
              "All tensors must be 2D");
  TORCH_CHECK(a.size(1) == b.size(1),
              "K dimensions must match");
  TORCH_CHECK(out.size(0) == a.size(0) && out.size(1) == b.size(0),
              "Output shape mismatch");
  TORCH_CHECK(a.scalar_type() == at::ScalarType::BFloat16,
              "Activations must be bf16");
  TORCH_CHECK(b.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "Weights must be fp8 e4m3fn");
  TORCH_CHECK(b_scales.scalar_type() == at::ScalarType::BFloat16,
              "Scales must be bf16");
  TORCH_CHECK(a.stride(1) == 1, "Activations must be row-major");
  TORCH_CHECK(b.stride(0) == 1, "Weights must be col-major");
  TORCH_CHECK(out.stride(1) == 1, "Output must be row-major");
  TORCH_CHECK(group_size > 0, "group_size must be positive");
  TORCH_CHECK(b_scales.dim() == 2, "Scales must be 2D");

  const c10::cuda::OptionalCUDAGuard device_guard(at::device_of(a));

  if (out.scalar_type() == at::ScalarType::BFloat16) {
    w8a16_fp8_dispatch<cutlass::bfloat16_t>(out, a, b, b_scales, group_size);
  } else {
    TORCH_CHECK(out.scalar_type() == at::ScalarType::Half,
                "Output must be bf16 or fp16");
    w8a16_fp8_dispatch<cutlass::half_t>(out, a, b, b_scales, group_size);
  }
}

TORCH_LIBRARY_IMPL_EXPAND(TORCH_EXTENSION_NAME, CUDA, m) {
  m.impl("cutlass_w8a16_fp8_mm", &cutlass_w8a16_fp8_mm);
}

}  // namespace vllm::w8a16
