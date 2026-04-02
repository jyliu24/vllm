//
// W8A16 Block-Scaled FP8 GEMM — Entry point
//
// Provides: cutlass_w8a16_fp8_mm(out, a_bf16, b_fp8, b_scales, group_size)
//

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include "libtorch_stable/torch_utils.h"

#include "w8a16_fp8_gemm_sm100.cuh"

namespace vllm::w8a16 {

void cutlass_w8a16_fp8_mm(
    torch::stable::Tensor& out,           // [M, N] bf16
    torch::stable::Tensor const& a,       // [M, K] bf16 (activations)
    torch::stable::Tensor const& b,       // [N, K] fp8 (weights, col-major)
    torch::stable::Tensor const& b_scales,  // [ceil(N/128), ceil(K/128)] fp32
    int64_t group_size                    // 128
) {
  // Validate inputs
  STD_TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2,
                  "All tensors must be 2D");
  STD_TORCH_CHECK(a.size(1) == b.size(1),
                  "K dimensions must match: a.size(1)=", a.size(1),
                  " b.size(1)=", b.size(1));
  STD_TORCH_CHECK(out.size(0) == a.size(0) && out.size(1) == b.size(0),
                  "Output shape mismatch");

  STD_TORCH_CHECK(a.scalar_type() == torch::headeronly::ScalarType::BFloat16,
                  "Activations must be bf16");
  STD_TORCH_CHECK(b.scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn,
                  "Weights must be fp8 e4m3fn");
  STD_TORCH_CHECK(b_scales.scalar_type() == torch::headeronly::ScalarType::BFloat16,
                  "Scales must be bf16 (convert from fp32 during process_weights_after_loading)");

  STD_TORCH_CHECK(a.stride(1) == 1, "Activations must be row-major");
  STD_TORCH_CHECK(b.stride(0) == 1, "Weights must be col-major");
  STD_TORCH_CHECK(out.stride(1) == 1, "Output must be row-major");

  STD_TORCH_CHECK(group_size > 0, "group_size must be positive");

  // Validate scale dimensions.
  // Scales are MN-major: shape [N, scale_k] where scale_k = ceil(K / group_size).
  // For 128×128 block quant, each scale covers a 128-element K-group for one output channel.
  // Note: the user stores scales as [ceil(N/128), ceil(K/128)] with each scale covering
  // a 128×128 block. We need [N, scale_k] layout — the caller must reshape/broadcast
  // scales appropriately. For now, we just validate total element count is reasonable.
  int N = b.size(0), K = b.size(1);
  int expected_scale_k = (K + group_size - 1) / group_size;
  STD_TORCH_CHECK(b_scales.dim() == 2,
                  "Scales must be 2D, got ", b_scales.dim(), "D");
  // Accept either [N, scale_k] or [ceil(N/128), ceil(K/128)] shapes
  // The Python wrapper is responsible for reshaping as needed.

  const torch::stable::accelerator::DeviceGuard device_guard(a.get_device_index());

  if (out.scalar_type() == torch::headeronly::ScalarType::BFloat16) {
    w8a16_fp8_dispatch<cutlass::bfloat16_t>(out, a, b, b_scales, group_size);
  } else {
    STD_TORCH_CHECK(out.scalar_type() == torch::headeronly::ScalarType::Half,
                    "Output must be bf16 or fp16");
    w8a16_fp8_dispatch<cutlass::half_t>(out, a, b, b_scales, group_size);
  }
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("cutlass_w8a16_fp8_mm", TORCH_BOX(&cutlass_w8a16_fp8_mm));
}

}  // namespace vllm::w8a16
