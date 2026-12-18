#pragma once

#include <ATen/ATen.h>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/kernel_hardware_info.h"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/compat/launch.hpp"

#include "../../register_policy.h"
#include "attention_kernel.hpp"

namespace deep_symm::ring_attn::bf16 {

using namespace cute;

template <int HeadDim>
struct PrefillTraits;

template <>
struct PrefillTraits<64> {
    using ShapeQK = Shape<_256, _64, _32>;
    using ShapePV = Shape<_256, _32, _64>;
    using ShapeOut = Shape<_256, _64>;
    using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
};

template <>
struct PrefillTraits<128> {
    using ShapeQK = Shape<_512, _64, _64>;
    using ShapePV = Shape<_512, _64, _64>;
    using ShapeOut = Shape<_512, _128>;
    using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
};

template <class Kernel>
void launch(sycl::queue& queue, typename Kernel::Params const& params) {
    namespace syclex = sycl::ext::oneapi::experimental;

    dim3 const block = Kernel::get_block_shape();
    dim3 const grid = Kernel::get_grid_shape(params);
    compat::experimental::launch_properties launch_props{syclex::work_group_scratch_size(Kernel::SharedStorageSize)};
    compat::experimental::kernel_properties kernel_props{syclex::sub_group_size<cute::intel::sg_size>, DEEPSYMM_GRF_PROP(512)};
    compat::experimental::launch_policy policy{
        compat::dim3(grid.x, grid.y, grid.z), compat::dim3(block.x, block.y, block.z), launch_props, kernel_props};
    compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel, false>(policy, queue, params);
}

template <int HeadDim, bool OneBatch, bool NoGQA>
void run_mapped(const at::Tensor& q,
                const at::Tensor& k,
                const at::Tensor& v,
                at::Tensor& out,
                at::Tensor& lse,
                float softmax_scale,
                int valid_kv_len,
                bool accumulate,
                sycl::queue& queue,
                const int* head_map) {
    using Element = cutlass::bfloat16_t;
    using Output = cutlass::bfloat16_t;
    using Traits = PrefillTraits<HeadDim>;
    using ShapeQK = typename Traits::ShapeQK;
    using ShapePV = typename Traits::ShapePV;
    using ShapeOut = typename Traits::ShapeOut;
    using SubgroupLayoutQK = typename Traits::SubgroupLayoutQK;
    using SubgroupLayoutPV = decltype(cutlass::fmha::collective::get_sg_layout_pv(SubgroupLayoutQK{}));
    using MmaOp = XE_DPAS_TT<8, float, Element>;
    using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MmaOp>, Layout<ShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<MMA_Atom<MmaOp>, Layout<ShapePV>, SubgroupLayoutPV>::TiledMMA;
    using StrideQ = Stride<int, _1, int, int>;
    using StrideK = Stride<int, _1, int, int>;
    using StrideV = Stride<_1, int, int, int>;
    using StrideO = Stride<int, _1, int, int>;
    using StrideScale = Stride<_1, int, int, int>;

    auto make_dummy_tensor = [](auto value, auto stride) {
        return make_tensor(make_gmem_ptr(&value), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };
    using TensorQ = decltype(make_dummy_tensor(Element{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(Element{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(Element{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(Output{}, StrideO{}));
    using TensorScale = decltype(make_dummy_tensor(float{}, StrideScale{}));

    using Mainloop = cutlass::fmha::collective::FMHAFwdMainloop<cutlass::fmha::XeDefault<2>,
                                                                false,
                                                                false,
                                                                false,
                                                                false,
                                                                false,
                                                                TiledMMAQK,
                                                                TiledMMAPV,
                                                                get<1>(ShapeOut{}) / get<1>(ShapePV{}),
                                                                TensorQ,
                                                                TensorK,
                                                                TensorV,
                                                                TensorScale,
                                                                TensorScale,
                                                                TensorScale,
                                                                TensorK,
                                                                TensorV>;
    using Scheduler = cutlass::mha::kernel::
        XeFHMAIndividualTileScheduler<OneBatch, NoGQA, false, false, false, cutlass::mha::kernel::fmha_gqa_disable_kv_prefetch<ShapeQK>()>;
    using ProblemShape = cutlass::fmha::kernel::FMHAProblemShape<false>;

    ProblemShape shape{int(q.size(0)), int(q.size(2)), int(k.size(2)), int(q.size(1)), valid_kv_len, 0, HeadDim, HeadDim};
    StrideQ stride_q{int(q.stride(1)), _1{}, int(q.stride(2)), int(q.stride(0))};
    StrideK stride_k{int(k.stride(1)), _1{}, int(k.stride(2)), int(k.stride(0))};
    StrideV stride_v{_1{}, int(v.stride(1)), int(v.stride(2)), int(v.stride(0))};
    StrideO stride_o{int(out.stride(1)), _1{}, int(out.stride(2)), int(out.stride(0))};
    float* lse_ptr = (lse.defined() && lse.numel() > 0) ? lse.data_ptr<float>() : nullptr;
    int const lse_s1 = lse_ptr ? int(lse.stride(1)) : 0;
    int const lse_s2 = lse_ptr ? int(lse.stride(2)) : 0;
    int const lse_s0 = lse_ptr ? int(lse.stride(0)) : 0;

    auto dispatch = [&](auto enable_lse_c, auto accum_c) {
        constexpr bool EnableLSE = decltype(enable_lse_c)::value;
        constexpr int Accum = decltype(accum_c)::value;
        using Epilogue =
            cutlass::fmha::collective::FMHAFwdEpilogue<Mainloop, ShapeOut, TensorO, void, void, XeStoreCachePolicy::kWT_WB_WB, EnableLSE, Accum>;
        using Kernel = cutlass::fmha::kernel::XeFMHAFwdKernel<ProblemShape, Mainloop, Epilogue, Scheduler>;

        typename Kernel::Arguments arguments{{}, {softmax_scale, nullptr, 0, nullptr}, {}, {}};
        arguments.kernel.shape = shape;
        arguments.kernel.Q = reinterpret_cast<Element const*>(q.data_ptr());
        arguments.kernel.dQ = stride_q;
        arguments.kernel.K = reinterpret_cast<Element const*>(k.data_ptr());
        arguments.kernel.dK = stride_k;
        arguments.kernel.V = reinterpret_cast<Element const*>(v.data_ptr());
        arguments.kernel.dV = stride_v;
        arguments.kernel.O = reinterpret_cast<Output*>(out.data_ptr());
        arguments.kernel.dO = stride_o;
        arguments.kernel.head_map = head_map;
        if constexpr (EnableLSE) {
            // The epilogue indexes as q*stride_lse_q + head*stride_lse_h, and
            // every caller passes `lse` as [B, Sq, Hq]: dim1 is the query and
            // dim2 is the head, which is exactly (s1, s2) in that order.
            arguments.epilogue = {lse_ptr, lse_s1, lse_s2, lse_s0, accumulate};
        }
        arguments.hw_info.device_id = q.get_device();
        arguments.hw_info.sm_count = int(queue.get_device().get_info<sycl::ext::intel::info::device::gpu_slices>() *
                                         queue.get_device().get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>());

        TORCH_CHECK(Kernel::can_implement(arguments), "BF16 ring prefill kernel cannot implement the requested shape");
        auto params = Kernel::to_underlying_arguments(arguments, nullptr);
        launch<Kernel>(queue, params);
    };

    if (!accumulate && lse_ptr == nullptr) {
        dispatch(std::false_type{}, std::integral_constant<int, 0>{});
    } else {
        dispatch(std::true_type{}, std::integral_constant<int, -1>{});
    }
}

// Slot-map-free entry point: every existing ring-attn caller keeps the
// identity head mapping.
template <int HeadDim, bool OneBatch, bool NoGQA>
void run(const at::Tensor& q,
         const at::Tensor& k,
         const at::Tensor& v,
         at::Tensor& out,
         at::Tensor& lse,
         float softmax_scale,
         int valid_kv_len,
         bool accumulate,
         sycl::queue& queue) {
    run_mapped<HeadDim, OneBatch, NoGQA>(q, k, v, out, lse, softmax_scale, valid_kv_len,
                                        accumulate, queue, nullptr);
}

}  // namespace deep_symm::ring_attn::bf16