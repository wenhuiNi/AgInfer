"""ctypes binding for the deployment C ABI in ``include/aginfer/c_api.h``.

This is a thin wrapper over ``libaginfer.so``: the same library and the same
code path that a C++ deployment executes. It never imports torch at module
load; torch is only used by :meth:`Session.allocate_io` and when a torch tensor
is passed to :meth:`Session.bind`.

The library is located from, in order: the ``library`` argument, the
``AGINFER_LIBRARY`` environment variable, then the dynamic loader search path.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping

from .aim import AimReader
from .errors import AgInferError, FormatError

__all__ = [
    "DType",
    "ExecutionInfo",
    "Location",
    "Model",
    "PortInfo",
    "PortKind",
    "Runtime",
    "RuntimeStatusError",
    "Session",
    "load_library",
]

RUNTIME_ABI_VERSION = 1
DEFAULT_PROFILE = 0xFFFFFFFF
MAX_TENSOR_RANK = 8


class DType(IntEnum):
    F32 = 1
    F16 = 2
    BF16 = 3
    F8_E4M3 = 4
    I32 = 5
    BOOL = 6

    @property
    def itemsize(self) -> int:
        return {DType.F32: 4, DType.F16: 2, DType.BF16: 2, DType.F8_E4M3: 1,
                DType.I32: 4, DType.BOOL: 1}[self]


class Location(IntEnum):
    HOST = 1
    DEVICE = 2


class PortKind(IntEnum):
    INPUT = 1
    OUTPUT = 2


class RuntimeStatusError(AgInferError):
    """A C ABI call returned a non-OK ``ai_status``."""

    def __init__(self, status: int, status_name: str, detail: str):
        super().__init__(f"{status_name}: {detail}" if detail else status_name)
        self.status = status
        self.status_name = status_name
        self.detail = detail


class _TensorView(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("struct_version", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32), ("location", ctypes.c_uint32),
        ("rank", ctypes.c_uint32), ("flags", ctypes.c_uint32),
        ("shape", ctypes.POINTER(ctypes.c_int64)), ("stride", ctypes.POINTER(ctypes.c_int64)),
        ("data", ctypes.c_void_p), ("byte_size", ctypes.c_uint64),
    ]


class _PortInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("struct_version", ctypes.c_uint32),
        ("port_id", ctypes.c_uint32), ("kind", ctypes.c_uint32),
        ("dtype", ctypes.c_uint32), ("location", ctypes.c_uint32),
        ("rank", ctypes.c_uint32), ("flags", ctypes.c_uint32),
        ("byte_size", ctypes.c_uint64),
        ("shape", ctypes.c_int64 * MAX_TENSOR_RANK), ("stride", ctypes.c_int64 * MAX_TENSOR_RANK),
        ("diagnostic_name", ctypes.c_char_p),
    ]


class _SessionOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("struct_version", ctypes.c_uint32),
        ("profile_index", ctypes.c_uint32), ("flags", ctypes.c_uint32),
    ]


class _TargetInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("struct_version", ctypes.c_uint32),
        ("platform", ctypes.c_uint32), ("cuda_arch", ctypes.c_uint32),
        ("runtime_abi", ctypes.c_uint32), ("flags", ctypes.c_uint32),
    ]


class _WorkspaceInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("struct_version", ctypes.c_uint32),
        ("arena_bytes", ctypes.c_uint64), ("workspace_bytes", ctypes.c_uint64),
    ]


class _ExecutionInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("struct_version", ctypes.c_uint32),
        ("commands_per_enqueue", ctypes.c_uint64), ("enqueues", ctypes.c_uint64),
        ("commands_submitted", ctypes.c_uint64), ("fallback_count", ctypes.c_uint64),
    ]


class _CudaGraphInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32), ("struct_version", ctypes.c_uint32),
        ("enabled", ctypes.c_uint32), ("instantiated", ctypes.c_uint32),
        ("node_count", ctypes.c_uint64), ("launches", ctypes.c_uint64),
    ]


def _declare(lib: ctypes.CDLL) -> None:
    p, u32, status = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32
    pp = ctypes.POINTER(ctypes.c_void_p)
    signatures = {
        "ai_runtime_create": (status, [p, pp]),
        "ai_runtime_destroy": (None, [p]),
        "ai_model_load": (status, [ctypes.c_char_p, pp]),
        "ai_model_destroy": (None, [p]),
        "ai_session_create": (status, [p, p, ctypes.POINTER(_SessionOptions), pp]),
        "ai_session_destroy": (None, [p]),
        "ai_session_prepare": (status, [p]),
        "ai_session_get_target_info": (status, [p, ctypes.POINTER(_TargetInfo)]),
        "ai_session_get_workspace_info": (status, [p, ctypes.POINTER(_WorkspaceInfo)]),
        "ai_session_get_port_count": (status, [p, u32, ctypes.POINTER(u32)]),
        "ai_session_get_port_info": (status, [p, u32, u32, ctypes.POINTER(_PortInfo)]),
        "ai_session_bind_input": (status, [p, u32, ctypes.POINTER(_TensorView)]),
        "ai_session_bind_output": (status, [p, u32, ctypes.POINTER(_TensorView)]),
        "ai_session_enqueue": (status, [p, p]),
        "ai_session_get_execution_info": (status, [p, u32, ctypes.POINTER(_ExecutionInfo)]),
        "ai_session_get_cuda_graph_info": (status, [p, ctypes.POINTER(_CudaGraphInfo)]),
        "ai_session_last_error": (ctypes.c_char_p, [p]),
        "ai_last_error": (ctypes.c_char_p, []),
        "ai_status_name": (ctypes.c_char_p, [status]),
    }
    for struct, name in ((_SessionOptions, "session_options"), (_TensorView, "tensor_view"),
                         (_PortInfo, "port_info"), (_TargetInfo, "target_info"),
                         (_WorkspaceInfo, "workspace_info"), (_ExecutionInfo, "execution_info"),
                         (_CudaGraphInfo, "cuda_graph_info")):
        signatures[f"ai_{name}_init"] = (None, [ctypes.POINTER(struct)])
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, name)
        function.restype = restype
        function.argtypes = argtypes


_LIBRARIES: dict[str, ctypes.CDLL] = {}


def load_library(library: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    """Load and type-annotate ``libaginfer.so``; repeated calls share the handle."""
    name = os.fspath(library) if library is not None else os.environ.get(
        "AGINFER_LIBRARY", "libaginfer.so")
    if name not in _LIBRARIES:
        try:
            lib = ctypes.CDLL(name)
        except OSError as exc:
            raise AgInferError(
                f"cannot load AgInfer runtime library {name!r}; build the CMake target "
                "'aginfer' and set AGINFER_LIBRARY to its path") from exc
        _declare(lib)
        _LIBRARIES[name] = lib
    return _LIBRARIES[name]


def _init(lib: ctypes.CDLL, struct: type[ctypes.Structure], name: str) -> Any:
    value = struct()
    getattr(lib, f"ai_{name}_init")(ctypes.byref(value))
    return value


def _check(lib: ctypes.CDLL, status: int, session: Any = None) -> None:
    if status == 0:
        return
    raw = lib.ai_session_last_error(session) if session else lib.ai_last_error()
    raise RuntimeStatusError(status, (lib.ai_status_name(status) or b"").decode(),
                             (raw or b"").decode(errors="replace"))


@dataclass(frozen=True)
class PortInfo:
    port_id: int
    kind: PortKind
    name: str
    dtype: DType
    location: Location
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    byte_size: int


@dataclass(frozen=True)
class ExecutionInfo:
    commands_per_enqueue: int
    enqueues: int
    commands_submitted: int
    fallback_count: int


@dataclass(frozen=True)
class CudaGraphInfo:
    enabled: bool
    instantiated: bool
    node_count: int
    launches: int


class Runtime:
    """Owns an ``ai_runtime``. Models and sessions keep it alive."""

    def __init__(self, library: str | os.PathLike[str] | None = None):
        self._lib = load_library(library)
        handle = ctypes.c_void_p()
        _check(self._lib, self._lib.ai_runtime_create(None, ctypes.byref(handle)))
        self._handle = handle

    def load(self, aim_path: str | os.PathLike[str]) -> "Model":
        return Model(self, aim_path)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ai_runtime_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "Runtime":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Model:
    """A loaded, mmapped AIM. Weights are uploaded per session at prepare."""

    def __init__(self, runtime: Runtime, aim_path: str | os.PathLike[str]):
        self.runtime = runtime
        self._lib = runtime._lib
        self.path = Path(aim_path)
        self._port_names: dict[int, str] | None = None
        handle = ctypes.c_void_p()
        _check(self._lib, self._lib.ai_model_load(os.fsencode(self.path), ctypes.byref(handle)))
        self._handle = handle

    def session(self, profile: int | None = None) -> "Session":
        return Session(self, profile)

    def port_names(self) -> dict[int, str]:
        """Port id -> name from the AIM graph section (v2 plans carry no names).

        Port ids follow the entry signature: inputs first, then outputs. The
        names are diagnostic metadata; binding always uses numeric port ids.
        """
        if self._port_names is None:
            try:
                graph = AimReader.read(self.path, verify_payloads=False).graph
            except FormatError:
                graph = {}
            entries = list(graph.get("inputs", ())) + list(graph.get("outputs", ()))
            self._port_names = {index: str(entry[0]) for index, entry in enumerate(entries)
                                if isinstance(entry, (list, tuple)) and entry}
        return self._port_names

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ai_model_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __enter__(self) -> "Model":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class Session:
    """One prepared execution of a model profile; not safe for concurrent use.

    Bind every port, then :meth:`prepare`, then :meth:`enqueue` repeatedly.
    Port addresses are frozen after prepare: update buffer contents, not
    bindings. The session keeps a reference to every bound tensor.
    """

    def __init__(self, model: Model, profile: int | None = None):
        self.model = model
        self._lib = lib = model._lib
        options = _init(lib, _SessionOptions, "session_options")
        options.profile_index = DEFAULT_PROFILE if profile is None else profile
        handle = ctypes.c_void_p()
        _check(lib, lib.ai_session_create(model.runtime._handle, model._handle,
                                          ctypes.byref(options), ctypes.byref(handle)))
        self._handle = handle
        self._bound: dict[tuple[PortKind, int], Any] = {}
        names = model.port_names()
        self.inputs = self._ports(PortKind.INPUT, names)
        self.outputs = self._ports(PortKind.OUTPUT, names)

    def _ports(self, kind: PortKind, names: Mapping[int, str]) -> tuple[PortInfo, ...]:
        lib, count = self._lib, ctypes.c_uint32()
        self._call(lib.ai_session_get_port_count(self._handle, kind, ctypes.byref(count)))
        ports = []
        for index in range(count.value):
            info = _init(lib, _PortInfo, "port_info")
            self._call(lib.ai_session_get_port_info(self._handle, kind, index, ctypes.byref(info)))
            name = ((info.diagnostic_name or b"").decode() or names.get(info.port_id)
                    or f"port{info.port_id}")
            ports.append(PortInfo(
                info.port_id, PortKind(info.kind), name,
                DType(info.dtype), Location(info.location), tuple(info.shape[:info.rank]),
                tuple(info.stride[:info.rank]), info.byte_size))
        return tuple(ports)

    def _call(self, status: int) -> None:
        _check(self._lib, status, self._handle)

    def port(self, port: str | int | PortInfo) -> PortInfo:
        """Look up a port by diagnostic name, numeric port id, or info."""
        if isinstance(port, PortInfo):
            return port
        matches = [p for p in self.inputs + self.outputs
                   if (p.name == port if isinstance(port, str) else p.port_id == port)]
        if len(matches) != 1:
            raise AgInferError(f"port {port!r} matches {len(matches)} ports")
        return matches[0]

    def bind_pointer(self, port: str | int | PortInfo, data: int, byte_size: int,
                     owner: Any = None) -> None:
        """Bind a raw address laid out exactly as the port contract says."""
        info = self.port(port)
        view = _init(self._lib, _TensorView, "tensor_view")
        shape = (ctypes.c_int64 * max(1, len(info.shape)))(*info.shape)
        stride = (ctypes.c_int64 * max(1, len(info.stride)))(*info.stride)
        view.dtype, view.location, view.rank = info.dtype, info.location, len(info.shape)
        view.shape, view.stride = shape, stride
        view.data, view.byte_size = data, byte_size
        bind = (self._lib.ai_session_bind_input if info.kind == PortKind.INPUT
                else self._lib.ai_session_bind_output)
        self._call(bind(self._handle, info.port_id, ctypes.byref(view)))
        self._bound[(info.kind, info.port_id)] = owner

    def bind(self, port: str | int | PortInfo, tensor: Any) -> None:
        """Bind a torch tensor after checking dtype, device, shape and stride."""
        info = self.port(port)
        torch = _torch()
        if tensor.dtype != _torch_dtype(torch, info.dtype):
            raise AgInferError(f"port {info.name}: dtype {tensor.dtype} != {info.dtype.name}")
        if tensor.is_cuda != (info.location == Location.DEVICE):
            raise AgInferError(f"port {info.name}: tensor device {tensor.device} "
                               f"does not match {info.location.name}")
        if tuple(tensor.shape) != info.shape or tuple(tensor.stride()) != info.stride:
            raise AgInferError(f"port {info.name}: shape/stride {tuple(tensor.shape)}/"
                               f"{tuple(tensor.stride())} != {info.shape}/{info.stride}")
        available = (tensor.untyped_storage().nbytes()
                     - tensor.storage_offset() * tensor.element_size())
        self.bind_pointer(info, tensor.data_ptr(), available, owner=tensor)

    def allocate_io(self, device: Any = "cuda") -> dict[str, Any]:
        """Allocate and bind a torch tensor for every port; returns name -> tensor.

        Host ports get pinned CPU tensors so async copies stay asynchronous.
        """
        torch = _torch()
        tensors: dict[str, Any] = {}
        for info in self.inputs + self.outputs:
            if info.name in tensors:
                raise AgInferError(f"duplicate port name {info.name!r}")
            on_device = info.location == Location.DEVICE
            tensor = torch.empty_strided(
                info.shape, info.stride, dtype=_torch_dtype(torch, info.dtype),
                device=device if on_device else "cpu", pin_memory=not on_device)
            self.bind(info, tensor)
            tensors[info.name] = tensor
        return tensors

    def prepare(self) -> None:
        self._call(self._lib.ai_session_prepare(self._handle))

    def enqueue(self, stream: Any = None) -> None:
        """Launch on ``stream``: None (legacy default), a raw handle, or a torch stream."""
        handle = getattr(stream, "cuda_stream", stream)
        self._call(self._lib.ai_session_enqueue(self._handle, handle or None))

    def execution_info(self, provider_id: int = 0) -> ExecutionInfo:
        info = _init(self._lib, _ExecutionInfo, "execution_info")
        self._call(self._lib.ai_session_get_execution_info(self._handle, provider_id,
                                                           ctypes.byref(info)))
        return ExecutionInfo(info.commands_per_enqueue, info.enqueues,
                             info.commands_submitted, info.fallback_count)

    def cuda_graph_info(self) -> CudaGraphInfo:
        info = _init(self._lib, _CudaGraphInfo, "cuda_graph_info")
        self._call(self._lib.ai_session_get_cuda_graph_info(self._handle, ctypes.byref(info)))
        return CudaGraphInfo(bool(info.enabled), bool(info.instantiated),
                             info.node_count, info.launches)

    def target_info(self) -> Mapping[str, int]:
        info = _init(self._lib, _TargetInfo, "target_info")
        self._call(self._lib.ai_session_get_target_info(self._handle, ctypes.byref(info)))
        return {"platform": info.platform, "cuda_arch": info.cuda_arch,
                "runtime_abi": info.runtime_abi}

    def workspace_info(self) -> Mapping[str, int]:
        info = _init(self._lib, _WorkspaceInfo, "workspace_info")
        self._call(self._lib.ai_session_get_workspace_info(self._handle, ctypes.byref(info)))
        return {"arena_bytes": info.arena_bytes, "workspace_bytes": info.workspace_bytes}

    def close(self) -> None:
        """Destroy the session. The caller must have synchronized its stream."""
        if getattr(self, "_handle", None):
            self._lib.ai_session_destroy(self._handle)
            self._handle = ctypes.c_void_p()
            self._bound.clear()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise AgInferError("torch is required for tensor binding; "
                           "use Session.bind_pointer without it") from exc
    return torch


def _torch_dtype(torch: Any, dtype: DType) -> Any:
    return {DType.F32: torch.float32, DType.F16: torch.float16, DType.BF16: torch.bfloat16,
            DType.F8_E4M3: torch.float8_e4m3fn, DType.I32: torch.int32,
            DType.BOOL: torch.bool}[dtype]
