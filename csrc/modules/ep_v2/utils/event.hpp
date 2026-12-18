#pragma once

#include <c10/xpu/XPUStream.h>
#include <memory>
#include <pybind11/pybind11.h>

#include "../common/exception.hpp"

#include "tensor.hpp"

namespace deep_symm::ep_v2 {

struct EventHandle {
    std::shared_ptr<torch::Event> event;
    tensor_list_t tensors_to_record;

    EventHandle() {
        event = std::make_shared<torch::Event>(torch::kXPU);
        event->record(c10::xpu::getCurrentXPUStream());
    }

    explicit EventHandle(const c10::xpu::XPUStream& stream) {
        event = std::make_shared<torch::Event>(torch::kXPU);
        event->record(stream);
    }

    EventHandle(const EventHandle& other) = default;

    void current_stream_wait() const { c10::xpu::getCurrentXPUStream().unwrap().wait(*event); }
};

static void register_event_apis(pybind11::module_& m) {
    pybind11::class_<EventHandle>(m, "EventHandle").def(pybind11::init<>()).def("current_stream_wait", &EventHandle::current_stream_wait);
}

}  // namespace deep_symm::ep_v2
