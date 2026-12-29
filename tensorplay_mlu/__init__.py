"""Cambricon MLU device backend for TensorPlay.

The backend fills TensorPlay's out-of-tree device slot: memory comes from
CNRT through a caching allocator, kernels run on CNNL, and every operator
without an MLU kernel runs on the host through the generic fallback.  The
device is named ``"mlu"``::

    import tensorplay as tp
    import tensorplay_mlu  # or let the tensorplay.backends entry point load it

    x = tp.randn(64, 64, device="mlu")
    y = (x @ x).relu().sum()

Importing ``tensorplay_mlu`` automatically registers Layer 0 hooks
(``tensorplay.ops.mega``, ``tp.accelerator.Graph``, ``tensorplay.nn.cache`` VMM
probe, and ``tensorplay.serve`` ``"magicmind"`` / ``"mlu"`` backends) without
compiling the native extension or importing unrelated third-party frameworks.
The native part is compiled against the installed Neuware toolkit on first
``load()`` (``$NEUWARE_HOME``, default ``/usr/local/neuware``) and cached under
``~/.cache/tensorplay_extensions``.
"""

from __future__ import annotations

import ctypes
import glob
import os
import threading

__all__ = [
    "available",
    "compiler",
    "distributed",
    "graph",
    "is_loaded",
    "load",
    "mega_ops",
    "neuware_home",
    "runtime",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_HERE, "csrc")
_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


def neuware_home() -> str:
    """Root of the Neuware toolkit the backend builds against."""
    return os.environ.get("NEUWARE_HOME") or "/usr/local/neuware"


def available() -> bool:
    """Whether the Neuware toolkit headers are present in this environment."""
    return os.path.isfile(os.path.join(neuware_home(), "include", "cnnl.h"))


def is_loaded() -> bool:
    return _LIB is not None


def _library() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError("the MLU backend is not loaded; call tensorplay_mlu.load()")
    return _LIB


def _build(verbose: bool) -> ctypes.CDLL:
    from tensorplay.utils import cpp_extension

    home = neuware_home()
    if not os.path.isfile(os.path.join(home, "include", "cnnl.h")):
        raise RuntimeError(f"Neuware toolkit not found under {home} (set NEUWARE_HOME)")
    libdir = os.path.join(home, "lib64")
    return cpp_extension.load(
        "tensorplay_mlu",
        sorted(glob.glob(os.path.join(_CSRC, "*.cpp"))),
        extra_cflags=["-O3", "-DNDEBUG", "-Wno-deprecated-declarations"],
        extra_ldflags=[f"-L{libdir}", "-lcnnl", "-lcnrt", "-lcncl", f"-Wl,-rpath,{libdir}"],
        extra_include_paths=[_CSRC, os.path.join(home, "include")],
        verbose=verbose,
    )


def _register_layer0_hooks() -> None:
    """Register Layer 0 ``ops.mega``, graph, VMM, and serve hooks safely."""
    try:
        from . import mega_ops as _mega_ops

        _mega_ops.register_mega_backend()
    except Exception:
        pass


def load(verbose: bool = False) -> None:
    """Build (once) and load the native backend, then name the device."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return
        import tensorplay as tp

        lib = _build(verbose)
        lib.tp_mlu_init.restype = ctypes.c_int
        if lib.tp_mlu_init() != 0:
            raise RuntimeError("registering the MLU host fallbacks failed")
        lib.tp_mlu_device_count.restype = ctypes.c_int
        lib.tp_mlu_memory_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        lib.tp_mlu_reset_peak_memory_stats.argtypes = [ctypes.c_int]
        lib.tp_mlu_last_error.restype = ctypes.c_char_p
        lib.tp_mlu_capture_ready.restype = ctypes.c_int
        lib.tp_mlu_capture_stats.argtypes = [ctypes.POINTER(ctypes.c_int64)]
        for entry in (
            lib.tp_mlu_capture_begin,
            lib.tp_mlu_capture_end,
            lib.tp_mlu_capture_invoke,
        ):
            entry.argtypes = [ctypes.c_int]
            entry.restype = ctypes.c_int
        lib.tp_mlu_capture_reset.argtypes = []
        lib.tp_mlu_capture_reset.restype = ctypes.c_int
        _LIB = lib

        tp.utils.rename_privateuse1_backend("mlu")
        tp.utils.generate_methods_for_privateuse1_backend()
        from . import runtime

        tp._register_device_module("mlu", runtime)

        # Registers the "cncl" distributed backend so MLU tensors can use it.
        from . import distributed as _distributed

        _distributed.register()

        _register_layer0_hooks()


def _autoload() -> None:
    """``tensorplay.backends`` entry point: load when the toolkit is present."""
    if available():
        load()


def __getattr__(name: str):
    if name in ("compiler", "distributed", "graph", "mega_ops", "runtime"):
        import importlib

        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_register_layer0_hooks()
