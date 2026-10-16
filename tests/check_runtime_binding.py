"""L2 check: aginfer.runtime (ctypes) and the C++ runner give identical bytes.

usage: check_runtime_binding.py AGINFER_RUN GOOD.aim BAD.aim
Requires AGINFER_LIBRARY and a GPU matching the fixture architecture.
"""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from aginfer.errors import AgInferError
from aginfer.runtime import DType, Location, PortKind, Runtime, RuntimeStatusError

runner, good, bad = sys.argv[1:4]
cudart = ctypes.CDLL("libcudart.so.12")
_p, _sz, _i = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
for _name, _args in {"cudaMalloc": [ctypes.POINTER(_p), _sz], "cudaFree": [_p],
                     "cudaMemcpy": [_p, _p, _sz, _i], "cudaStreamCreateWithFlags": [ctypes.POINTER(_p), ctypes.c_uint],
                     "cudaStreamSynchronize": [_p], "cudaStreamDestroy": [_p],
                     "cudaEventCreate": [ctypes.POINTER(_p)], "cudaEventRecord": [_p, _p],
                     "cudaEventSynchronize": [_p],
                     "cudaEventElapsedTime": [ctypes.POINTER(ctypes.c_float), _p, _p]}.items():
    getattr(cudart, _name).argtypes = _args
H2D, D2H = 1, 2


def cuda(status: int) -> None:
    if status:
        raise RuntimeError(f"CUDA error {status}")


def device_alloc(size: int) -> ctypes.c_void_p:
    pointer = ctypes.c_void_p()
    cuda(cudart.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(size)))
    return pointer


rng = np.random.default_rng(7)
x = rng.standard_normal(256).astype(np.float32)
y = rng.standard_normal(256).astype(np.float32)
expected = ((x + y).astype(np.float32) + y).astype(np.float32)

with tempfile.TemporaryDirectory() as scratch:
    work = Path(scratch)
    x.tofile(work / "x.bin"); y.tofile(work / "y.bin")
    cpp = subprocess.run([runner, good, "--runs", "2", "--in", f"0={work / 'x.bin'}",
                          "--in", f"1={work / 'y.bin'}", "--out", f"2={work / 'out.bin'}"],
                         capture_output=True, text=True, check=True)
    receipt = json.loads(cpp.stdout)
    cpp_out = (work / "out.bin").read_bytes()
    missing = subprocess.run([runner, good, "--in", f"0={work / 'x.bin'}"],
                             capture_output=True, text=True)
    assert missing.returncode == 1 and "input port 1 has no --in file" in missing.stderr, \
        missing.stderr

runtime = Runtime()
model = runtime.load(good)
session = model.session()
assert [(p.name, p.kind, p.dtype, p.location, p.shape, p.stride, p.byte_size)
        for p in session.inputs + session.outputs] == [
    ("x", PortKind.INPUT, DType.F32, Location.DEVICE, (256,), (1,), 1024),
    ("y", PortKind.INPUT, DType.F32, Location.DEVICE, (256,), (1,), 1024),
    ("out", PortKind.OUTPUT, DType.F32, Location.DEVICE, (256,), (1,), 1024)]
assert session.target_info()["cuda_arch"] in (89, 110, 120)

buffers = {name: device_alloc(1024) for name in ("x", "y", "out")}
for name, host in (("x", x), ("y", y)):
    cuda(cudart.cudaMemcpy(buffers[name], host.ctypes.data, ctypes.c_size_t(1024), H2D))
try:
    session.bind_pointer("x", buffers["x"].value, 512)
    raise AssertionError("short buffer was accepted")
except RuntimeStatusError as error:
    assert error.status_name == "INVALID_ARGUMENT", error
try:
    session.port("missing")
    raise AssertionError("unknown port was accepted")
except AgInferError:
    pass
for name, pointer in buffers.items():
    session.bind_pointer(name, pointer.value, 1024)
session.prepare()
stream = ctypes.c_void_p()
cuda(cudart.cudaStreamCreateWithFlags(ctypes.byref(stream), 1))
session.enqueue(stream.value)
session.enqueue(stream.value)
cuda(cudart.cudaStreamSynchronize(stream))
python_out = np.empty(256, np.float32)
cuda(cudart.cudaMemcpy(python_out.ctypes.data, buffers["out"], ctypes.c_size_t(1024), D2H))

assert python_out.tobytes() == cpp_out, "Python and C++ outputs differ"
assert np.array_equal(python_out, expected), "output differs from the NumPy reference"
execution, graph = session.execution_info(), session.cuda_graph_info()
assert (execution.commands_per_enqueue, execution.commands_submitted, execution.fallback_count,
        graph.node_count, graph.launches) == (
    receipt["commands_per_enqueue"], receipt["commands_submitted"], receipt["fallback_count"],
    receipt["graph_nodes"], receipt["graph_launches"]), (execution, graph, receipt)
assert graph.enabled and graph.instantiated and execution.enqueues == 2

broken = runtime.load(bad).session()
for name, pointer in buffers.items():
    broken.bind_pointer(name, pointer.value, 1024)
try:
    broken.prepare()
    raise AssertionError("corrupt module prepared")
except RuntimeStatusError as error:
    assert error.detail, error
broken.close()

session.close(); model.close(); runtime.close()
cuda(cudart.cudaStreamDestroy(stream))
for pointer in buffers.values():
    cuda(cudart.cudaFree(pointer))

isolated = subprocess.run([sys.executable, "-c",
    "import sys, aginfer.runtime; assert 'torch' not in sys.modules"], check=False)
assert isolated.returncode == 0, "importing aginfer.runtime pulled in torch"
print("Python binding matches the C++ runner bit for bit; ledger and refusals agree")
