"""Dynamic mode: execute a lowered plan command by command (design M1).

``CommandExecutor`` takes the same executable plan, packed weights and AOT CUBIN
that an AIM variant holds — either straight from ``compiler.pipeline.build_source``
(no AIM written) or read back from an AIM — and drives every command through
``libaginfer_dev``. Commands are prepared by the same native code as deployment
sessions, so with the plan layout (one arena at the planned offsets) and the same
fixed algorithms the results equal the static runtime bit for bit (L3).

Device memory comes from the CUDA runtime through ctypes; torch is not required.
The library is located from the ``library`` argument, ``AGINFER_DEV_LIBRARY``,
then the dynamic loader path.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .aim import AimReader
from .errors import AgInferError
from .executable import (ExecutableDType, ExecutablePlan, ExecutablePortKind, ExecutableValueRegion,
                         _parsed_alias_roots, parse_executable_plan)
from .lowering.command import COMMAND_RECORD, OperandAccess
from .schema import CudaArch

__all__ = ["CommandExecutor", "DevStatusError", "DevPort"]

_NUMPY = {ExecutableDType.F32: np.float32, ExecutableDType.F16: np.float16, ExecutableDType.BF16: np.uint16,
          ExecutableDType.I32: np.int32, ExecutableDType.BOOL: np.uint8, ExecutableDType.F8_E4M3: np.uint8}
_CHUNK = 64 << 20


class DevStatusError(AgInferError):
    """A libaginfer_dev or CUDA runtime call failed."""


class _DevBuffer(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("struct_version", ctypes.c_uint32),
                ("data", ctypes.c_void_p), ("bytes", ctypes.c_uint64),
                ("access", ctypes.c_uint32), ("reserved", ctypes.c_uint32)]


class _Cuda:
    """The few CUDA runtime calls the executor needs, with explicit argtypes."""

    def __init__(self) -> None:
        lib = self.lib = ctypes.CDLL("libcudart.so.12")
        p, sz, i = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        for name, args in {"cudaMalloc": [ctypes.POINTER(p), sz], "cudaFree": [p],
                           "cudaMemcpy": [p, p, sz, i], "cudaMemset": [p, i, sz],
                           "cudaStreamCreateWithFlags": [ctypes.POINTER(p), ctypes.c_uint],
                           "cudaStreamSynchronize": [p], "cudaStreamDestroy": [p],
                           "cudaStreamBeginCapture": [p, i], "cudaStreamEndCapture": [p, ctypes.POINTER(p)],
                           "cudaGraphInstantiate": [ctypes.POINTER(p), p, ctypes.c_ulonglong],
                           "cudaGraphLaunch": [p, p], "cudaGraphDestroy": [p], "cudaGraphExecDestroy": [p],
                           "cudaDeviceGetAttribute": [ctypes.POINTER(i), i, i], "cudaGetDevice": [ctypes.POINTER(i)],
                           "cudaGetErrorString": [i]}.items():
            getattr(lib, name).argtypes = args
        lib.cudaGetErrorString.restype = ctypes.c_char_p

    def check(self, error: int, what: str) -> None:
        if error:
            raise DevStatusError(f"{what}: {self.lib.cudaGetErrorString(error).decode()}")

    def malloc(self, size: int) -> int:
        pointer = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(pointer), max(size, 1)), "cudaMalloc")
        return pointer.value

    def arch(self) -> int:
        device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        self.check(self.lib.cudaGetDevice(ctypes.byref(device)), "cudaGetDevice")
        self.check(self.lib.cudaDeviceGetAttribute(ctypes.byref(major), 75, device), "compute major")
        self.check(self.lib.cudaDeviceGetAttribute(ctypes.byref(minor), 76, device), "compute minor")
        return major.value * 10 + minor.value


def _load_dev(library: str | os.PathLike[str] | None) -> ctypes.CDLL:
    name = os.fspath(library) if library is not None else os.environ.get("AGINFER_DEV_LIBRARY", "libaginfer_dev.so")
    try:
        lib = ctypes.CDLL(name)
    except OSError as exc:
        raise AgInferError(f"cannot load {name!r}; build the CMake target 'aginfer_dev' "
                           "and set AGINFER_DEV_LIBRARY to its path") from exc
    p, u32, u64, status = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32
    for name, restype, args in (
            ("ai_dev_ops_abi_version", u32, []),
            ("ai_dev_context_create", status, [u32, p, u64, ctypes.POINTER(p)]),
            ("ai_dev_context_destroy", None, [p]),
            ("ai_dev_command_prepare", status, [p, p, p, u64, ctypes.POINTER(_DevBuffer), u32,
                                                ctypes.POINTER(_DevBuffer), ctypes.POINTER(p)]),
            ("ai_dev_command_execute", status, [p, p]),
            ("ai_dev_command_destroy", None, [p]),
            ("ai_dev_last_error", ctypes.c_char_p, []),
            ("ai_status_name", ctypes.c_char_p, [status])):
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, args
    if lib.ai_dev_ops_abi_version() != 1:
        raise AgInferError("libaginfer_dev ABI differs from this Python package")
    return lib


@dataclass(frozen=True)
class DevPort:
    port_id: int
    kind: ExecutablePortKind
    name: str
    dtype: ExecutableDType
    shape: tuple[int, ...]
    byte_size: int


@dataclass(frozen=True)
class _Weights:
    path: Path | None
    offset: int
    size: int
    data: bytes | None = None


class CommandExecutor:
    """Execute one executable plan command by command (``layout="plan"``).

    The executor owns all device memory: planned weights/arena/state/workspace and
    one buffer per port. Use ``write``/``read`` for port contents, ``prepare`` once,
    then ``run`` (optionally after ``capture`` to replay all commands as one graph).
    """

    def __init__(self, plan: ExecutablePlan | bytes, cubin: bytes, weights: _Weights,
                 port_names: dict[int, str] | None = None, *, library: str | os.PathLike[str] | None = None):
        self.plan = plan if isinstance(plan, ExecutablePlan) else parse_executable_plan(plan)
        self._cubin, self._weights = bytes(cubin), weights
        if weights.size != self.plan.weights_bytes:
            raise AgInferError("packed weights differ in size from the plan")
        self._cuda, self._dev = _Cuda(), _load_dev(library)
        if self._cuda.arch() != int(self.plan.target_arch):
            raise AgInferError(f"plan targets {self.plan.target_arch.name_string}, device is sm{self._cuda.arch()}")
        names = port_names or {}
        self.ports = tuple(DevPort(p.port_id, p.kind, names.get(p.port_id, f"port{p.port_id}"),
                                   self.plan.values[p.value_id].dtype, self.plan.values[p.value_id].shape,
                                   self.plan.values[p.value_id].byte_size) for p in self.plan.ports)
        self._by_name = {p.name: p for p in self.ports}
        self._regions: dict[str, int] = {}
        self._port_buffers: dict[int, int] = {}
        self._context = ctypes.c_void_p()
        self._commands: list[ctypes.c_void_p] = []
        self._stream = ctypes.c_void_p()
        self._graph = ctypes.c_void_p()
        self._allocate()

    @classmethod
    def from_build(cls, build: Any, **kwargs: Any) -> "CommandExecutor":
        """Use a ``compiler.pipeline.NativeBuild`` directly; no AIM is written."""
        names = {i: str(entry[0]) for i, entry in enumerate(tuple(build.entry_inputs) + tuple(build.entry_outputs))}
        return cls(build.plan, build.cubin, _Weights(build.weights_path, 0, build.weights_bytes), names, **kwargs)

    @classmethod
    def from_aim(cls, path: str | os.PathLike[str], **kwargs: Any) -> "CommandExecutor":
        """Read the variant for the current device from an AIM (the same bytes a session loads)."""
        info = AimReader.read(path, verify_payloads=False)
        variant = info.select_variant(CudaArch(_Cuda().arch()))
        with open(path, "rb") as stream:
            stream.seek(variant.kernels.offset); cubin = stream.read(variant.kernels.size)
            stream.seek(variant.plan.offset); plan = stream.read(variant.plan.size)
        entries = list(info.graph.get("inputs", ())) + list(info.graph.get("outputs", ()))
        names = {i: str(entry[0]) for i, entry in enumerate(entries)}
        return cls(plan, cubin, _Weights(Path(path), variant.weights.offset, variant.weights.size), names, **kwargs)

    # Memory ------------------------------------------------------------------
    def _allocate(self) -> None:
        cuda, plan = self._cuda, self.plan
        for region, size in (("weights", plan.weights_bytes), ("arena", plan.arena_bytes),
                             ("state", plan.state_bytes), ("workspace", plan.workspace_bytes)):
            self._regions[region] = cuda.malloc(size)
        for port in self.ports:
            self._port_buffers[port.port_id] = cuda.malloc(port.byte_size)
        self._upload_weights()
        cuda.check(cuda.lib.cudaMemset(self._regions["state"], 0, plan.state_bytes), "zero state")

    def _upload_weights(self) -> None:
        w, base = self._weights, self._regions["weights"]
        if w.data is not None:
            buffer = np.frombuffer(w.data, np.uint8)
            self._cuda.check(self._cuda.lib.cudaMemcpy(base, buffer.ctypes.data, w.size, 1), "upload weights")
            return
        with open(w.path, "rb") as stream:
            stream.seek(w.offset)
            for done in range(0, w.size, _CHUNK):
                chunk = np.frombuffer(stream.read(min(_CHUNK, w.size - done)), np.uint8)
                self._cuda.check(self._cuda.lib.cudaMemcpy(base + done, chunk.ctypes.data, chunk.size, 1),
                                 "upload weights")

    def port(self, port: str | int) -> DevPort:
        found = self._by_name.get(port) if isinstance(port, str) else next(
            (p for p in self.ports if p.port_id == port), None)
        if found is None:
            raise AgInferError(f"unknown port {port!r}")
        return found

    def write(self, port: str | int, value: np.ndarray) -> None:
        info = self.port(port)
        array = np.ascontiguousarray(value, dtype=_NUMPY[info.dtype])
        if array.nbytes != info.byte_size:
            raise AgInferError(f"port {info.name} expects {info.byte_size} bytes, got {array.nbytes}")
        self._cuda.check(self._cuda.lib.cudaMemcpy(self._port_buffers[info.port_id], array.ctypes.data,
                                                   array.nbytes, 1), f"write {info.name}")

    def read(self, port: str | int) -> np.ndarray:
        info = self.port(port)
        array = np.empty(info.shape, _NUMPY[info.dtype])
        self._cuda.check(self._cuda.lib.cudaMemcpy(array.ctypes.data, self._port_buffers[info.port_id],
                                                   array.nbytes, 2), f"read {info.name}")
        return array

    # Commands ----------------------------------------------------------------
    def _value_buffers(self) -> list[tuple[int, int]]:
        """(address, bytes) per plan value, by the same rules as ExecutableSession::Prepare."""
        plan, values = self.plan, self.plan.values
        bases = {ExecutableValueRegion.WEIGHTS: self._regions["weights"],
                 ExecutableValueRegion.ARENA: self._regions["arena"],
                 ExecutableValueRegion.STATE: self._regions["state"]}
        resolved = [(bases[v.region] + v.offset, v.byte_size) if v.region in bases else (0, 0) for v in values]
        roots = _parsed_alias_roots(list(values))
        for port in plan.ports:
            root = roots[port.value_id]
            resolved[root] = (self._port_buffers[port.port_id], values[root].byte_size)
        return [resolved[roots[i]] for i in range(len(values))]

    def prepare(self) -> None:
        if self._commands:
            return
        dev = self._dev
        status = dev.ai_dev_context_create(int(self.plan.target_arch), ctypes.c_char_p(self._cubin), len(self._cubin),
                                           ctypes.byref(self._context))
        self._check(status, "dev context")
        values = self._value_buffers()
        roots = _parsed_alias_roots(list(self.plan.values))
        immutable = {ExecutableValueRegion.WEIGHTS, ExecutableValueRegion.EXTERNAL_INPUT}
        for index, command in enumerate(self.plan.command_stream.commands):
            operands = (_DevBuffer * max(1, len(command.operands)))()
            for slot, operand in enumerate(command.operands):
                address, size = values[operand.value_id]
                if not address or operand.byte_offset >= size:
                    raise AgInferError(f"command {index} references unavailable value storage")
                if operand.access != OperandAccess.READ and \
                        self.plan.values[roots[operand.value_id]].region in immutable:
                    raise AgInferError(f"command {index} attempts to write immutable storage")
                operands[slot] = _DevBuffer(ctypes.sizeof(_DevBuffer), 1, address + operand.byte_offset,
                                            size - operand.byte_offset, int(operand.access), 0)
            workspace = None
            if command.workspace_bytes:
                workspace = _DevBuffer(ctypes.sizeof(_DevBuffer), 1,
                                       self._regions["workspace"] + command.workspace_offset,
                                       command.workspace_bytes, int(OperandAccess.READ_WRITE), 0)
            record = COMMAND_RECORD.pack(int(command.tag), command.provider_id, command.abi_major,
                                         command.abi_minor, 1 if command.capture_safe else 0, 0,
                                         len(command.operands), len(command.payload), 0,
                                         command.workspace_offset, command.workspace_bytes,
                                         bytes.fromhex(command.capability_digest), b"\0" * 8)
            handle = ctypes.c_void_p()
            status = dev.ai_dev_command_prepare(self._context, ctypes.c_char_p(record), ctypes.c_char_p(command.payload),
                                                len(command.payload),
                                                operands, len(command.operands),
                                                ctypes.byref(workspace) if workspace is not None else None,
                                                ctypes.byref(handle))
            self._check(status, f"command {index} prepare")
            self._commands.append(handle)
        self._cuda.check(self._cuda.lib.cudaStreamCreateWithFlags(ctypes.byref(self._stream), 1), "stream")

    def capture(self) -> None:
        """Record every command once into a CUDA graph; ``run`` then replays it."""
        self.prepare()
        cuda = self._cuda
        cuda.check(cuda.lib.cudaStreamBeginCapture(self._stream, 1), "begin capture")  # thread-local mode
        try:
            for index, handle in enumerate(self._commands):
                self._check(self._dev.ai_dev_command_execute(handle, self._stream), f"command {index} capture")
        finally:
            graph = ctypes.c_void_p()
            ended = cuda.lib.cudaStreamEndCapture(self._stream, ctypes.byref(graph))
        cuda.check(ended, "end capture")
        try:
            cuda.check(cuda.lib.cudaGraphInstantiate(ctypes.byref(self._graph), graph, 0), "instantiate")
        finally:
            cuda.lib.cudaGraphDestroy(graph)

    def run(self) -> None:
        """Execute all commands in plan order (or replay the captured graph) and wait."""
        self.prepare()
        if self._graph:
            self._cuda.check(self._cuda.lib.cudaGraphLaunch(self._graph, self._stream), "graph launch")
        else:
            for index, handle in enumerate(self._commands):
                self._check(self._dev.ai_dev_command_execute(handle, self._stream), f"command {index}")
        self._cuda.check(self._cuda.lib.cudaStreamSynchronize(self._stream), "synchronize")

    def _check(self, status: int, what: str) -> None:
        if status:
            name = (self._dev.ai_status_name(status) or b"").decode()
            raise DevStatusError(f"{what}: {name}: {(self._dev.ai_dev_last_error() or b'').decode()}")

    def close(self) -> None:
        if not hasattr(self, "_cuda"):
            return
        cuda = self._cuda
        if self._stream:
            cuda.lib.cudaStreamSynchronize(self._stream)
        if self._graph:
            cuda.lib.cudaGraphExecDestroy(self._graph); self._graph = ctypes.c_void_p()
        for handle in self._commands:
            self._dev.ai_dev_command_destroy(handle)
        self._commands.clear()
        if self._context:
            self._dev.ai_dev_context_destroy(self._context); self._context = ctypes.c_void_p()
        if self._stream:
            cuda.lib.cudaStreamDestroy(self._stream); self._stream = ctypes.c_void_p()
        for pointer in list(self._regions.values()) + list(self._port_buffers.values()):
            cuda.lib.cudaFree(pointer)
        self._regions.clear(); self._port_buffers.clear()

    def __enter__(self) -> "CommandExecutor":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
