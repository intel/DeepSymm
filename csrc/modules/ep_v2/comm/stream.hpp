#pragma once

#include <cstdlib>
#include <cstring>

#include <c10/xpu/XPUStream.h>
#include <torch/python.h>

#include "../utils/event.hpp"

namespace deep_symm::ep_v2::comm {

// `EP_V2_COMM_STREAM` selects where communication kernels run:
//   "high" (default): a dedicated high-priority stream; "normal": a dedicated normal-priority stream;
//   "current": the caller's current stream (no second hardware queue, no overlap with compute)
enum class CommStreamMode { kHigh, kNormal, kCurrent };

static CommStreamMode get_comm_stream_mode() {
    static const auto mode = [] {
        const char* value = std::getenv("EP_V2_COMM_STREAM");
        if (value == nullptr or std::strcmp(value, "high") == 0)
            return CommStreamMode::kHigh;
        if (std::strcmp(value, "normal") == 0)
            return CommStreamMode::kNormal;
        if (std::strcmp(value, "current") == 0)
            return CommStreamMode::kCurrent;
        EP_HOST_UNREACHABLE("EP_V2_COMM_STREAM must be high, normal or current");
    }();
    return mode;
}

static c10::xpu::XPUStream get_comm_stream() {
    if (get_comm_stream_mode() == CommStreamMode::kCurrent)
        return c10::xpu::getCurrentXPUStream();
    static const auto comm_stream = c10::xpu::getStreamFromPool(get_comm_stream_mode() == CommStreamMode::kHigh);
    return comm_stream;
}

static torch::Event create_event(const c10::xpu::XPUStream& stream) {
    auto event = torch::Event(torch::kXPU);
    event.record(stream);
    return event;
}

static void stream_wait(const c10::xpu::XPUStream& stream, const c10::xpu::XPUStream& event_stream) {
    // Same stream (`EP_V2_COMM_STREAM=current`): already ordered
    if (stream.id() == event_stream.id())
        return;
    stream.unwrap().wait(create_event(event_stream));
}

static void stream_wait(const c10::xpu::XPUStream& stream, const EventHandle& event) {
    stream.unwrap().wait(*event.event);
}

}  // namespace deep_symm::ep_v2::comm
