// Fused L2 of the mega MoE: the greedy MXFP4W2 / W4A8 grouped GEMM of grouped_gemm/xe_3 with an optional fused
// local unpermute, push to the source ranks and combine (its Fuse instantiations, GreedyFuseKernel).
// Built twice: the MXFP4 kernel is the `l2x` submodule of deep_symm.mega._C (see xe3_fused_pybind.cpp); the W4A8 kernel is
// deep_symm.mega._C_l2x_w4a8 (l2x_w4a8.cpp, L2X_W4A8=1), linked with IGC's DisableRecompilation (see setup.py): the fused
// epilogue pushes its first compile past IGC's spill threshold, and the retry IGC then does avoids spills but runs its GEMM
// ~75% slower. The option is per module and the MXFP4 kernel is faster with the retry, hence two modules.
#ifndef L2X_W4A8
#define L2X_W4A8 0
#endif
#include <cstdlib>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/extension.h>

#include <limits>

#include "mxfp4_checks.hpp"
#include "grouped_gemm/xe_3/kernel/xe_moe_gemm_greedy.hpp"
#include "grouped_gemm/xe_3/runner/greedy_mxfp4_traits.hpp"
#include "grouped_gemm/xe_3/runner/greedy_traits_w4a8.hpp"

namespace gg = gpu::cutlass_kernel::grouped_gemm;

namespace {

constexpr int kBlock = 32;

// Upper bound of the persistent grid (the Half launch doubles it).
int64_t max_workers(sycl::queue const& queue) {
    const auto device = queue.get_device();
    return 2 * device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
        device.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
}

// fp4 (MXFP4W2): a: [rows, K/2] e2m1 bytes; otherwise (W4A8): a: [rows, K] e4m3 bytes. a_scale: UE8M0 in the quantize layout, b: prepacked
// [E, N, K/2] (uint8 or float4_e2m1fn_x2), b_scale: logical [E, N, K/32], N-major memory (uint8 or float8_e8m0fnu). With fuse,
// fused_out[slot] = sum of row_weight[r] * output[r] over the rows r of table[slot]; counters and last_marks ([slots, stride] int32) must
// be zeroed by the caller. With peers (int64 symmetric region base per rank, the ep_combine_ll layout: uint32 flags[ranks][flag_groups],
// then at data_offset BF16 inbox[2][ranks][push_tokens][N], then uint32 marks[2][ranks][push_tokens]) the result is pushed instead of
// stored: slot = source * push_tokens + token goes to the source's inbox[push_tag & 1][rank][token] with its mark set to push_tag, then
// every workgroup sets its flag on every rank. With combined
// ([push_tokens, N] BF16) the kernel then waits for every rank's flags and sums the valid received rows, as ep_combine_ll does.
void forward(const torch::Tensor& a,
             const torch::Tensor& a_scale,
             const torch::Tensor& b,
             const torch::Tensor& b_scale,
             const torch::Tensor& counts,
             const torch::Tensor& output,
             int64_t num_tokens,
             bool fuse,
             const std::optional<torch::Tensor>& row_slot,
             const std::optional<torch::Tensor>& slot_hits,
             const std::optional<torch::Tensor>& table,
             const std::optional<torch::Tensor>& row_weight,
             const std::optional<torch::Tensor>& counters,
             const std::optional<torch::Tensor>& last_marks,
             const std::optional<torch::Tensor>& fused_out,
             const std::optional<torch::Tensor>& peers,
             int64_t rank,
             int64_t data_offset,
             int64_t flag_groups,
             int64_t push_tokens,
             int64_t push_tag,
             const std::optional<torch::Tensor>& combined,
             int64_t check_every,
             bool fp4) {
    using Dtype = gg::GreedyDtype;
    TORCH_CHECK(a.is_xpu(), "a must be on XPU");
    const c10::DeviceGuard guard(a.device());
    const int64_t k = fp4 ? 2 * a.size(1) : a.size(1);
    // MXFP4W2 drops its Mid buckets below MinK, which this prefill launch does not handle; W4A8 has no such limit.
    const int64_t min_k = fp4 ? gg::GreedyTraits<Dtype::MXFP4W2>::MinK : 64;
    TORCH_CHECK(a.dim() == 2 && b.dim() == 3 && b.size(0) == counts.numel() && output.size(0) == a.size(0) && b.size(1) == output.size(1),
                "expected a [rows,K/2], b [experts,N,K/2], output [rows,N]");
    TORCH_CHECK(b.size(2) * 2 == k && k % 64 == 0 && k >= min_k && output.size(1) % 16 == 0, "unsupported K/N");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16 && output.is_contiguous() && counts.scalar_type() == at::kInt, "bad dtypes");
    TORCH_CHECK(deep_ep::mega_checks::is_mxfp4_weight_dtype(b.scalar_type()) && b.is_contiguous(),
                "b must be contiguous uint8 or float4_e2m1fn_x2");
    TORCH_CHECK(deep_ep::mega_checks::is_ue8m0_scale_dtype(b_scale.scalar_type()) &&
                    deep_ep::mega_checks::is_n_major_scale(b_scale, b.size(0), b.size(1), k / kBlock),
                "b_scale must be N-major uint8/float8_e8m0fnu [experts, N, K / 32] (contiguous when transposed on the last two dims)");
    TORCH_CHECK(a_scale.numel() >= (a.size(0) + 3 * counts.numel()) * (k / kBlock), "a_scale buffer is too small");
    auto& queue = c10::xpu::getCurrentXPUStream(a.get_device()).queue();
    gg::GreedyArguments args{};
    args.a = a.data_ptr();
    args.sa = a_scale.data_ptr();
    args.b = b.data_ptr();
    args.sb = b_scale.data_ptr();
    args.d = output.data_ptr();
    args.counts = counts.data_ptr<int32_t>();
    args.n = output.size(1);
    args.k = k;
    args.b_k = k;
    args.groups = counts.numel();
    args.total_rows = a.size(0);
    if (fuse) {
        TORCH_CHECK(row_slot && slot_hits && table && row_weight && counters && last_marks && fused_out, "fusion needs all fuse tensors");
        TORCH_CHECK(row_slot->scalar_type() == at::kInt && slot_hits->scalar_type() == at::kInt && table->scalar_type() == at::kInt &&
                        counters->scalar_type() == at::kInt && last_marks->scalar_type() == at::kInt &&
                        row_weight->scalar_type() == at::kFloat && fused_out->scalar_type() == at::kBFloat16 && table->dim() == 2 &&
                        counters->dim() == 2 && fused_out->size(1) == output.size(1) && row_slot->numel() >= a.size(0) &&
                        row_weight->numel() >= a.size(0) && output.size(1) % 8 == 0,
                    "bad fuse tensors");
        args.fuse_row_slot = row_slot->data_ptr<int32_t>();
        args.fuse_slot_hits = slot_hits->data_ptr<int32_t>();
        args.fuse_table = table->data_ptr<int32_t>();
        args.fuse_weight = row_weight->data_ptr<float>();
        args.fuse_counters = counters->data_ptr<int32_t>();
        args.fuse_last_marks = last_marks->data_ptr<int32_t>();
        args.fuse_out = reinterpret_cast<uint16_t*>(fused_out->data_ptr());
        args.fuse_topk = int(table->size(1));
        args.fuse_stride = int(counters->size(1));
        args.fuse_slots = int(counters->size(0));
        TORCH_CHECK(table->size(1) <= gg::kFuseMaxHits, "at most kFuseMaxHits hits a slot");
        // n % 512 also makes n a multiple of every tile width, which the column counts rely on.
        TORCH_CHECK(args.n % (8 * gg::kFuseBlockVecs * 16) == 0, "N must be a multiple of 512");
        // check_every <= 0: every tile when pushing, kFuseCheckEvery otherwise.
        args.fuse_check_every = check_every > 0 ? int(check_every) : peers ? 1 : gg::kFuseCheckEvery;
        if (peers) {
            TORCH_CHECK(peers->scalar_type() == at::kLong && peers->is_xpu() && peers->dim() == 1, "peers: int64 [ranks] on XPU");
            TORCH_CHECK(push_tokens > 0 && args.fuse_slots == peers->numel() * push_tokens, "slots must be ranks * push_tokens");
            TORCH_CHECK(0 <= rank && rank < peers->numel() && push_tag > 0 && push_tag <= std::numeric_limits<uint32_t>::max(),
                        "bad rank or tag");
            TORCH_CHECK(flag_groups >= max_workers(queue) && data_offset % 64 == 0 &&
                            data_offset >= peers->numel() * flag_groups * int64_t(sizeof(uint32_t)),
                        "bad push layout");
            args.fuse_peers = peers->data_ptr<int64_t>();
            args.fuse_data_offset = data_offset;
            args.fuse_tokens = int(push_tokens);
            args.fuse_ranks = int(peers->numel());
            args.fuse_rank = int(rank);
            args.fuse_groups = int(flag_groups);
            args.fuse_tag = uint32_t(push_tag);
            // L2X_FUSE_ORDER: kFuseOrder* bits (default both) -- hot experts first, row tiles interleaved across ranks.
            static const int fuse_order = [] {
                const char* env = std::getenv("L2X_FUSE_ORDER");
                return env ? std::atoi(env) : gg::kFuseOrderHotFirst | gg::kFuseOrderInterleave;
            }();
            args.fuse_order = fuse_order;
            // L2X_OWNER_CHUNK: owner slot blocks dealt round-robin (default 16; 0: contiguous ranges).
            static const int owner_chunk = [] {
                const char* env = std::getenv("L2X_OWNER_CHUNK");
                return env ? std::max(0, std::atoi(env)) : 16;
            }();
            args.fuse_owner_chunk = owner_chunk;
            if (combined) {
                TORCH_CHECK(combined->is_xpu() && combined->scalar_type() == at::kBFloat16 && combined->is_contiguous() &&
                                combined->dim() == 2 && combined->size(0) == push_tokens && combined->size(1) == output.size(1),
                            "combined must be contiguous BF16 [push_tokens, N]");
                args.fuse_combined = reinterpret_cast<uint16_t*>(combined->data_ptr());
            }
        }
    }
    args.stream_d = !gg::greedy::is_decode_shape(args.total_rows) && args.n % 32 == 0 && (reinterpret_cast<uintptr_t>(args.d) & 63) == 0 &&
        args.total_rows * int64_t(args.n) * 2 > gg::greedy_llc_bytes(queue);
    TORCH_CHECK(fp4 != bool(L2X_W4A8),
                L2X_W4A8 ? "_C_l2x_w4a8 runs only W4A8 (fp4=False), use _C.l2x" : "_C.l2x runs only MXFP4 (fp4=True), use _C_l2x_w4a8");
    torch::Tensor counter;
    auto run = [&](auto dtype_tag, auto launch) {
        constexpr Dtype kDtype = decltype(dtype_tag)::value;
        args.dynamic_scheduler =
            !gg::mxfp4_decode_takes(kDtype, args.n, args.k, args.groups, args.total_rows, int(num_tokens), false, false) &&
            gg::greedy_wants_dynamic<kDtype>(queue, args.n, args.k, args.groups, args.total_rows, int(num_tokens));
        if (args.dynamic_scheduler) {
            counter = torch::zeros({1}, counts.options());
            args.tile_counter = counter.data_ptr<int32_t>();
        }
        launch();
    };
#if !L2X_W4A8
    {
        // The path launch_greedy takes for a w2 prefill without bias (MXFP4 prefill kernel, NativeNoBias).
        using Traits = gg::GreedyTraits<Dtype::MXFP4W2>;
        run(std::integral_constant<Dtype, Dtype::MXFP4W2>{}, [&] {
            constexpr auto kStore = gg::GreedyStore::NativeNoBias;
            static const bool plain = std::getenv("L2X_PLAIN") != nullptr;
            args.fuse_on = fuse;
            if (fuse || !plain)
                gg::launch_greedy_general<Dtype::MXFP4W2,
                                          Traits::MidN,
                                          Traits::PrefillNormalN,
                                          Traits::TileK,
                                          kStore,
                                          false,
                                          true,
                                          false,
                                          false,
                                          false,
                                          false,
                                          false,
                                          0,
                                          true,
                                          true>(queue, args, 0, 0);
            else
                gg::launch_greedy_general<Dtype::MXFP4W2, Traits::MidN, Traits::PrefillNormalN, Traits::TileK, kStore, false, true>(
                    queue, args, 0, 0);
        });
    }
#else
    {
        // Only the general kernel runs the fused epilogue, so the W4A8 decode launches launch_greedy may pick are skipped.
        // CheckAlignment picks the aligned scale-copy pipeline per tile, so one instantiation serves every K.
        using Traits = gg::GreedyTraits<Dtype::W4A8>;
        constexpr int kTileK = Traits::TileK;
        run(std::integral_constant<Dtype, Dtype::W4A8>{}, [&] {
            // Half-width tiles run a 2x grid, the grid the flags are laid out for, and measured faster than full width at 64 and 256 rows
            // an expert.
            constexpr auto kStore = gg::GreedyStore::CheckAlignment;
            if (fuse)
                gg::launch_greedy_normal<Dtype::W4A8, 256, kTileK, kStore, false, true, true>(queue, args, 0, 0);
            else
                gg::launch_greedy_normal<Dtype::W4A8, 256, kTileK, kStore, false, true>(queue, args, 0, 0);
        });
    }
#endif
}

}  // namespace

void register_l2x(pybind11::module_ m) {
    m.def("forward",
          &forward,
          pybind11::arg("a"),
          pybind11::arg("a_scale"),
          pybind11::arg("b"),
          pybind11::arg("b_scale"),
          pybind11::arg("counts"),
          pybind11::arg("output"),
          pybind11::arg("num_tokens"),
          pybind11::arg("fuse") = false,
          pybind11::arg("row_slot") = pybind11::none(),
          pybind11::arg("slot_hits") = pybind11::none(),
          pybind11::arg("table") = pybind11::none(),
          pybind11::arg("row_weight") = pybind11::none(),
          pybind11::arg("counters") = pybind11::none(),
          pybind11::arg("last_marks") = pybind11::none(),
          pybind11::arg("fused_out") = pybind11::none(),
          pybind11::arg("peers") = pybind11::none(),
          pybind11::arg("rank") = 0,
          pybind11::arg("data_offset") = 0,
          pybind11::arg("flag_groups") = 0,
          pybind11::arg("push_tokens") = 0,
          pybind11::arg("push_tag") = 0,
          pybind11::arg("combined") = pybind11::none(),
          pybind11::arg("check_every") = 0,
          pybind11::arg("fp4") = !L2X_W4A8);
    m.def("max_workers", [] { return max_workers(c10::xpu::getCurrentXPUStream().queue()); });
}

#if L2X_W4A8
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    register_l2x(m);
}
#endif
