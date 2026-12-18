from typing import Any, Optional, Tuple

import torch

from ._C import EventHandle


class EventOverlap:
    """
    A wrapper class to manage XPU events, also for better overlapping convenience.

    Attributes:
        event: the XPU event captured.
        extra_tensors: tensors kept alive until this overlap object is released.
    """

    def __init__(
        self, event: Optional[EventHandle] = None, extra_tensors: Optional[Tuple[torch.Tensor, ...]] = None
    ) -> None:
        """
        Initialize the class.

        Arguments:
            event: the XPU event captured.
            extra_tensors: tensors whose lifetime must cover the asynchronous operation.
        """
        self.event = event
        self.extra_tensors = extra_tensors

    def current_stream_wait(self) -> None:
        """
        The current stream `torch.xpu.current_stream()` waits for the event to be finished.
        """
        if self.event is None:
            raise RuntimeError("EventOverlap.current_stream_wait() called but no event is set.")
        self.event.current_stream_wait()

    def __enter__(self) -> Any:
        """
        Utility for overlapping and Python `with` syntax.

        You can overlap the kernels on the current stream with the following example:
        ```python
        event_overlap = event_after_all_to_all_kernels()
        with event_overlap:
            do_something_on_current_stream()
        # After exiting the `with` scope, the current stream will wait for the event to be finished.
        ```
        """
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Utility for overlapping and Python `with` syntax.

        Please follow the example in the `__enter__` function.
        """
        if self.event is not None:
            self.event.current_stream_wait()


def check_pcie_connections(group):
    """TODO: check later for necessity"""
    return None
