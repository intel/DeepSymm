#pragma once

#include <c10/xpu/XPUStream.h>

#include "stream.hpp"
#include "../kernels/comm/api.hpp"
#include "../kernels/comm/barrier.hpp"

namespace deep_symm::ep_v2::comm {

static void barrier(const Context& group,
                    void* signals,
                    const c10::xpu::XPUStream& stream,
                    const int64_t& num_gpu_timeout_cycles,
                    const bool& with_cpu_sync,
                    const bool& sequential,
                    const bool& flush_stores = true,
                    const bool& wait_comm_stream = false) {
    if (with_cpu_sync) {
        c10::xpu::syncStreamsOnDevice();
    } else if (wait_comm_stream) {
        stream_wait(stream, get_comm_stream());
    }

    launch_barrier(group.get_symm_handle(),
                   signals,
                   group.scaleout_rank_idx,
                   group.scaleup_rank_idx,
                   group.num_scaleout_ranks,
                   group.num_scaleup_ranks,
                   num_gpu_timeout_cycles,
                   group.is_scaleup_pcie,
                   flush_stores,
                   sequential,
                   stream);

    if (with_cpu_sync) {
        c10::xpu::syncStreamsOnDevice();
    } else if (wait_comm_stream) {
        // To work with APIs with previous events
        stream_wait(get_comm_stream(), stream);
    }
}

}  // namespace deep_symm::ep_v2::comm
