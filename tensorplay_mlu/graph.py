"""Recording a fixed sequence of device work and replaying it in one call.

A decode step issues the same operators on the same shapes every token, so
the cost of issuing them is overhead that a recording can remove: the device
records the work once and runs the whole sequence again with a single
invocation.

    graph = Graph()
    logits = graph.capture(lambda: model(token, position_ids=positions, past_key_values=cache))
    token.copy_(next_token)
    graph.replay()
    ... logits now holds the result of the replayed step ...

The class also implements the ``capture_begin()`` / ``capture_end()`` /
``replay()`` / ``reset()`` contract consumed by ``tp.accelerator.Graph`` so
upper Mega runtimes can capture MLU execution graphs without vendor-specific
branches.
"""

from __future__ import annotations

import contextlib
import ctypes
import threading
from collections.abc import Iterator
from typing import Any

from . import _library, runtime

__all__ = [
    "Graph",
    "MLUGraph",
    "graph",
    "graph_pool_handle",
    "is_current_stream_capturing",
]

_CAPTURE_TLS = threading.local()


def _check(status: int) -> None:
    if status == 0:
        return
    message = _library().tp_mlu_last_error()
    text = message.decode("utf-8", "replace") if message else ""
    raise RuntimeError(text or "recording the sequence failed")


def graph_pool_handle() -> Any:
    """Return an opaque memory-pool token (CNRT task-graph capture manages its own blocks)."""
    return None


def is_current_stream_capturing() -> bool:
    """Return ``True`` while this thread is capturing an MLU task graph."""
    return bool(getattr(_CAPTURE_TLS, "capturing", False))


class Graph:
    """A recorded sequence of device work that replays in one call."""

    def __init__(self) -> None:
        self._outputs = None
        self._ready = False
        self._capture_device: int | None = None

    @property
    def ready(self) -> bool:
        return bool(_library().tp_mlu_capture_ready())

    def pool(self) -> Any:
        """Return the graph memory pool handle (``None`` for CNRT default capture blocks)."""
        return None

    def capture_begin(
        self,
        pool: Any = None,
        capture_error_mode: str = "global",
        stream: Any = None,
    ) -> None:
        """Begin recording device work on the current MLU queue."""
        del pool, capture_error_mode, stream
        lib = _library()
        index = runtime.current_device()
        runtime.synchronize()
        _check(lib.tp_mlu_capture_begin(index))
        self._capture_device = index
        _CAPTURE_TLS.capturing = True

    def capture_end(self) -> None:
        """Finish recording and instantiate the replayable CNRT task graph."""
        index = (
            self._capture_device
            if self._capture_device is not None
            else runtime.current_device()
        )
        try:
            _check(_library().tp_mlu_capture_end(index))
            self._ready = True
        except BaseException:
            self._abandon(index)
            raise
        finally:
            self._capture_device = None
            _CAPTURE_TLS.capturing = False

    def capture(self, body):
        """Record what one call to ``body`` queues, and return its value."""
        self.capture_begin()
        try:
            outputs = body()
        except BaseException:
            index = (
                self._capture_device
                if self._capture_device is not None
                else runtime.current_device()
            )
            self._capture_device = None
            _CAPTURE_TLS.capturing = False
            self._abandon(index)
            raise
        self.capture_end()
        self._outputs = outputs
        return outputs

    def replay(self) -> None:
        """Queue another run of the recording on the current device."""
        if not self._ready:
            raise RuntimeError("nothing has been recorded yet")
        _check(_library().tp_mlu_capture_invoke(runtime.current_device()))

    def reset(self) -> None:
        """Drop the recording and give back the blocks it held."""
        _check(_library().tp_mlu_capture_reset())
        self._outputs = None
        self._ready = False
        self._capture_device = None
        _CAPTURE_TLS.capturing = False

    def stats(self) -> tuple[int, int]:
        """Blocks handed out while recording, and blocks the recording holds."""
        out = (ctypes.c_int64 * 2)()
        _library().tp_mlu_capture_stats(out)
        return int(out[0]), int(out[1])

    def _abandon(self, index: int) -> None:
        try:
            _library().tp_mlu_capture_end(index)
        except Exception:  # noqa: BLE001 - the original failure is the one to raise
            pass
        try:
            _check(_library().tp_mlu_capture_reset())
        except Exception:  # noqa: BLE001
            pass


MLUGraph = Graph


@contextlib.contextmanager
def graph(
    mlu_graph: Graph,
    pool: Any = None,
    stream: Any = None,
    capture_error_mode: str = "global",
) -> Iterator[Graph]:
    """Context manager capturing device work into ``mlu_graph``."""
    mlu_graph.capture_begin(
        pool=pool,
        capture_error_mode=capture_error_mode,
        stream=stream,
    )
    try:
        yield mlu_graph
    except BaseException:
        index = (
            mlu_graph._capture_device
            if mlu_graph._capture_device is not None
            else runtime.current_device()
        )
        mlu_graph._capture_device = None
        _CAPTURE_TLS.capturing = False
        mlu_graph._abandon(index)
        raise
    else:
        mlu_graph.capture_end()
