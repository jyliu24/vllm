#pragma once
//
// W8A16 Block-Scaled FP8 GEMM for Blackwell (sm100)
//
// Computes: D_bf16 = A_bf16 × dequant(B_fp8, B_scales)
//   where B_fp8 weights have 128×128 block quantization with fp32 scales,
//   and A_bf16 activations are untouched (no activation quantization).
//
// Implementation:
//   Uses CUTLASS 4.x sm100 mixed-input builder
//   (sm100_mixed_input_umma_builder.inl).
//   In the CUTLASS transposed formulation:
//     CUTLASS-A = B_fp8 weights (narrow type, with group/block scales)
//     CUTLASS-B = A_bf16 activations (wide type = MMA type)
//   The builder generates a pipeline that:
//     1. Loads fp8 weights + bf16 activations via TMA
//     2. Upconverts fp8 → bf16 in registers, applying scales
//     3. Executes bf16×bf16 UMMA tensor core instructions
//     4. Writes bf16 output via TMA epilogue
//
//   This is the "swap-AB" pattern used by vLLM's existing sm100 kernels.
//

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cute/tensor.hpp"

#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "cutlass_extensions/common.hpp"

namespace vllm::w8a16 {

using namespace cute;

// ============================================================================
// Kernel template
// ============================================================================
//
// In the user-facing API:
//   A = bf16 activations [M, K], RowMajor
//   B = fp8 weights [N, K], ColumnMajor (stored transposed)
//   B_scales = fp32 [ceil(N/ScaleGranN), ceil(K/ScaleGranK)], group scales
//   D = bf16 output [M, N], RowMajor
//
// We compute D = A × B^T using the swap-AB trick:
//   D^T = B × A^T  (in CUTLASS terms)
//   CUTLASS-A = B (fp8, narrow, RowMajor with scales)
//   CUTLASS-B = A^T (bf16, wide, ColumnMajor)
//   CUTLASS-D = D^T (bf16, ColumnMajor → our RowMajor after transpose)
//

template <class OutType, int ScaleGranularityK,
          class MmaTileShape, class ClusterShape,
          class KernelSchedule>
struct w8a16_gemm_sm100 {
  // -- Narrow operand (fp8 weights = CUTLASS-A) --
  using ElementA = cutlass::float_e4m3_t;
  using LayoutA = cutlass::layout::RowMajor;  // weights stored row-major
  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;  // 16

  // Group scale for narrow operand.
  // Scales are stored as bf16 (converted from fp32 during process_weights_after_loading).
  // Using bf16 scales matches CUTLASS mixed-input builder expectations and reduces
  // SMEM pressure (vs float32). The precision loss is negligible for block scales.
  using ElementScale = cutlass::bfloat16_t;
  // Scale layout: row-major [N, scale_k] where scale_k = ceil_div(K, group_size)
  using LayoutScale = cutlass::layout::RowMajor;

  // We pass (ElementA, ElementScale) as a tuple to the CollectiveBuilder
  // so it recognizes this as a mixed-input problem with A being narrow+scaled.
  using ElementPairA = cute::tuple<ElementA, ElementScale>;
  using LayoutPairA = cute::tuple<LayoutA, LayoutScale>;

  // -- Wide operand (bf16 activations = CUTLASS-B) --
  using ElementB = cutlass::bfloat16_t;
  using LayoutB = cutlass::layout::ColumnMajor;  // transposed row-major
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;  // 8

  // -- Output --
  using ElementD = OutType;
  using LayoutD = cutlass::layout::ColumnMajor;  // transposed → user sees RowMajor
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  using ElementC = void;  // no bias
  using LayoutC = LayoutD;
  static constexpr int AlignmentC = AlignmentD;

  using ElementAccumulator = float;
  using ElementCompute = float;

  using ArchTag = cutlass::arch::Sm100;
  using OperatorClass = cutlass::arch::OpClassTensorOp;

  // Epilogue: simple linear combination (alpha=1, beta=0)
  static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;
  using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecialized1Sm;
  using DefaultOperation = cutlass::epilogue::fusion::LinearCombination<
      ElementD, ElementCompute, ElementC, float, RoundStyle>;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag, OperatorClass, MmaTileShape, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAccumulator, ElementCompute,
          ElementC, LayoutC, AlignmentC,
          ElementD, LayoutD, AlignmentD,
          EpilogueSchedule,
          DefaultOperation>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass,
          ElementPairA,      // narrow (fp8) + scale
          LayoutPairA,       // (RowMajor, RowMajor)
          AlignmentA,
          ElementB,          // wide (bf16)
          LayoutB,           // ColumnMajor
          AlignmentB,
          ElementAccumulator,
          MmaTileShape,
          ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<
              static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
          KernelSchedule>::CollectiveOp;

  using KernelType = enable_sm100f_only<cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>>;

  struct GemmKernel : public KernelType {};
};

// ============================================================================
// Kernel caller — handles the swap-AB logic and scale layout
// ============================================================================

template <typename Gemm>
void w8a16_gemm_caller(
    torch::Tensor& out,          // [M, N] bf16, RowMajor
    torch::Tensor const& a,      // [M, K] bf16, RowMajor (activations)
    torch::Tensor const& b,      // [N, K] fp8, ColumnMajor (weight, contiguous along K)
    torch::Tensor const& b_scales,  // [N, ceil(K/group_size)] bf16 block scales
    int64_t group_size                    // scale group size along K dimension (128)
) {
  using GemmKernel = typename Gemm::GemmKernel;

  using ElementA = typename Gemm::ElementA;    // fp8 (CUTLASS-A = weights)
  using ElementB = typename Gemm::ElementB;    // bf16 (CUTLASS-B = activations)
  using ElementD = typename Gemm::ElementD;
  using ElementScale = typename Gemm::ElementScale;

  // User dimensions
  int32_t M = a.size(0);  // batch/sequence
  int32_t K = a.size(1);  // hidden dim
  int32_t N = b.size(0);  // output dim (b is [N, K])
  int32_t scale_k = (K + static_cast<int32_t>(group_size) - 1) / static_cast<int32_t>(group_size);

  // In CUTLASS transposed problem: problem shape is (N, M, K, L=1)
  auto prob_shape = cute::make_shape(N, M, K, 1);

  // CUTLASS-A = fp8 weights [N, K] row-major (in the transposed problem)
  using StrideA = typename GemmKernel::StrideA;
  auto stride_a = cutlass::make_cute_packed_stride(
      StrideA{}, cute::make_shape(N, K, 1));

  // CUTLASS-B = bf16 activations, transposed: [M, K] row-major → [K, M] col-major
  using StrideB = typename GemmKernel::StrideB;
  auto stride_b = cutlass::make_cute_packed_stride(
      StrideB{}, cute::make_shape(M, K, 1));

  // Output: D^T is [N, M] col-major (= [M, N] row-major after transpose)
  using StrideC = typename GemmKernel::StrideC;
  auto stride_c = cutlass::make_cute_packed_stride(
      StrideC{}, cute::make_shape(N, M, 1));

  // Scale stride: [N, scale_k] row-major (MN-major as required by CUTLASS)
  using StrideScale = typename Gemm::CollectiveMainloop::StrideScale;
  auto stride_scale = cutlass::make_cute_packed_stride(
      StrideScale{}, cute::make_shape(N, scale_k, 1));

  auto a_ptr = static_cast<ElementA const*>(b.data_ptr());      // CUTLASS-A = fp8 weights
  auto b_ptr = static_cast<ElementB const*>(a.data_ptr());      // CUTLASS-B = bf16 activations
  auto scale_ptr = static_cast<ElementScale const*>(b_scales.data_ptr());
  auto d_ptr = static_cast<ElementD*>(out.data_ptr());

  // Mainloop args: {ptr_A, stride_A, ptr_B, stride_B, ptr_scale, stride_scale, group_size}
  typename GemmKernel::MainloopArguments mainloop_args{
      a_ptr, stride_a, b_ptr, stride_b,
      scale_ptr, stride_scale,
      static_cast<int>(group_size)};

  typename GemmKernel::EpilogueArguments epilogue_args{
      {}, d_ptr, stride_c, d_ptr, stride_c};

  // Launch the CUTLASS GEMM kernel
  using GemmOp = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  GemmOp gemm_op;
  cutlass::KernelHardwareInfo hw_info;
  typename GemmKernel::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      prob_shape, mainloop_args, epilogue_args, hw_info};
  CUTLASS_CHECK(gemm_op.can_implement(args));
  size_t workspace_size = gemm_op.get_workspace_size(args);
  auto workspace = torch::empty(workspace_size,
      torch::TensorOptions().dtype(torch::kUInt8).device(a.device()));
  auto stream = at::cuda::getCurrentCUDAStream(a.device().index());
  CUTLASS_CHECK(gemm_op.run(args, workspace.data_ptr(), stream));
}

// ============================================================================
// Dispatch — choose tile/cluster shapes based on problem size
// ============================================================================

template <typename OutType>
void w8a16_fp8_dispatch(
    torch::Tensor& out,
    torch::Tensor const& a,
    torch::Tensor const& b,
    torch::Tensor const& b_scales,
    int64_t group_size) {

  using Schedule1Sm = cutlass::gemm::KernelTmaWarpSpecialized1SmMixedInputSm100;
  using Schedule2Sm = cutlass::gemm::KernelTmaWarpSpecialized2SmMixedInputSm100;

  int32_t M = a.size(0);
  int32_t N = b.size(0);
  int32_t K = a.size(1);

  // Heuristic tile selection based on M dimension
  // (for inference, M is typically small: 1–4096)
  if (M <= 16) {
    // Small batch: narrow M tile, wide K tile for better weight reuse
    w8a16_gemm_caller<w8a16_gemm_sm100<
        OutType, 128, Shape<_128, _16, _128>,
        Shape<_1, _1, _1>, Schedule1Sm>>(
        out, a, b, b_scales, group_size);
  } else if (M <= 64) {
    w8a16_gemm_caller<w8a16_gemm_sm100<
        OutType, 128, Shape<_128, _64, _128>,
        Shape<_1, _1, _1>, Schedule1Sm>>(
        out, a, b, b_scales, group_size);
  } else if (M <= 128) {
    w8a16_gemm_caller<w8a16_gemm_sm100<
        OutType, 128, Shape<_128, _128, _128>,
        Shape<_1, _1, _1>, Schedule1Sm>>(
        out, a, b, b_scales, group_size);
  } else {
    // Large batch: use 2-SM cooperative
    w8a16_gemm_caller<w8a16_gemm_sm100<
        OutType, 128, Shape<_256, _128, _128>,
        Shape<_2, _1, _1>, Schedule2Sm>>(
        out, a, b, b_scales, group_size);
  }
}

}  // namespace vllm::w8a16
