#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/Exception.h>
#include <ishmem.h>
#include <ishmemx.h>
#include <torch/library.h>

#include <cstring>
#include <vector>

namespace deep_symm::ishmem_runtime {

std::vector<int64_t> get_unique_id() {
    ishmemx_uniqueid_t unique_id{};
    const int result = ishmemx_get_uniqueid(&unique_id);
    TORCH_CHECK(result == 0, "ishmemx_get_uniqueid failed with ", result);

    const auto* bytes = reinterpret_cast<const uint8_t*>(&unique_id);
    return {bytes, bytes + sizeof(unique_id)};
}

at::Tensor init(const at::Tensor& reference, const std::vector<int64_t>& root_unique_id, int64_t rank, int64_t world_size) {
    TORCH_CHECK(reference.device().is_xpu(), "iSHMEM initialization requires an XPU tensor");
    TORCH_CHECK(root_unique_id.size() == sizeof(ishmemx_uniqueid_t), "unexpected iSHMEM unique ID size");
    TORCH_CHECK(rank >= 0 && rank < world_size, "invalid iSHMEM rank/world size");

    c10::DeviceGuard guard(reference.device());

    int initialized = 0;
    ishmemx_query_initialized(&initialized);
    if (initialized) {
        TORCH_CHECK(ishmem_my_pe() == rank, "iSHMEM was already initialized with PE ", ishmem_my_pe(), ", expected ", rank);
        TORCH_CHECK(ishmem_n_pes() == world_size, "iSHMEM was already initialized with ", ishmem_n_pes(), " PEs, expected ", world_size);
        return reference;
    }

    ishmemx_uniqueid_t unique_id{};
    auto* bytes = reinterpret_cast<uint8_t*>(&unique_id);
    for (size_t i = 0; i < root_unique_id.size(); ++i) {
        TORCH_CHECK(root_unique_id[i] >= 0 && root_unique_id[i] <= 255, "invalid byte in iSHMEM unique ID");
        bytes[i] = static_cast<uint8_t>(root_unique_id[i]);
    }

    ishmemx_attr_t attr{};
    attr.runtime = ISHMEMX_RUNTIME_MPI;
    attr.initialize_runtime = true;
    attr.gpu = true;
    attr.device_idx = reference.device().index();
    attr.use_uid = true;
    attr.nranks = static_cast<int>(world_size);
    attr.rank = static_cast<int>(rank);
    attr.uid = &unique_id;
    ishmemx_init_attr(&attr);

    TORCH_CHECK(ishmem_my_pe() == rank, "iSHMEM initialized with PE ", ishmem_my_pe(), ", expected ", rank);
    TORCH_CHECK(ishmem_n_pes() == world_size, "iSHMEM initialized with ", ishmem_n_pes(), " PEs, expected ", world_size);
    ishmem_barrier_all();
    return reference;
}

}  // namespace deep_symm::ishmem_runtime

TORCH_LIBRARY_FRAGMENT(deep_symm, m) {
    m.def("_ishmem_get_unique_id() -> int[]");
    m.def("_ishmem_init(Tensor reference, int[] root_unique_id, int rank, int world_size) -> Tensor");
}

TORCH_LIBRARY_IMPL(deep_symm, CatchAll, m) {
    m.impl("_ishmem_get_unique_id", deep_symm::ishmem_runtime::get_unique_id);
    m.impl("_ishmem_init", deep_symm::ishmem_runtime::init);
}
