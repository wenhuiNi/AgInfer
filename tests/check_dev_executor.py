"""L3 check: aginfer.dev.CommandExecutor equals a deployment session bit for bit.

usage: check_dev_executor.py GOOD.aim BAD.aim
Requires AGINFER_LIBRARY, AGINFER_DEV_LIBRARY and a GPU matching the fixture.
"""
import ctypes
import sys

import numpy as np

from aginfer.dev import CommandExecutor, DevStatusError
from aginfer.runtime import Runtime

good, bad = sys.argv[1:3]
cudart = ctypes.CDLL("libcudart.so.12")
cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
cudart.cudaDeviceSynchronize.argtypes = []
cudart.cudaFree.argtypes = [ctypes.c_void_p]

rng = np.random.default_rng(11)
inputs = {"x": rng.standard_normal(256).astype(np.float32), "y": rng.standard_normal(256).astype(np.float32)}

# Static: deployment session through the public C ABI.
session = Runtime().load(good).session()
buffers = {}
for port in session.inputs + session.outputs:
    pointer = ctypes.c_void_p(); assert not cudart.cudaMalloc(ctypes.byref(pointer), port.byte_size)
    buffers[port.name] = pointer
    session.bind_pointer(port, pointer.value, port.byte_size)
for name, value in inputs.items():
    assert not cudart.cudaMemcpy(buffers[name], value.ctypes.data, value.nbytes, 1)
session.prepare(); session.enqueue(None); assert not cudart.cudaDeviceSynchronize()
static = np.empty(256, np.float32)
assert not cudart.cudaMemcpy(static.ctypes.data, buffers["out"], static.nbytes, 2)
session.close()

# Dynamic: the same plan, one command at a time through libaginfer_dev.
with CommandExecutor.from_aim(good) as executor:
    assert [p.name for p in executor.ports] == ["x", "y", "out"]
    for name, value in inputs.items():
        executor.write(name, value)
    executor.write("out", np.full(256, np.nan, np.float32))
    executor.run()
    dynamic = executor.read("out")
    assert dynamic.tobytes() == static.tobytes(), "dynamic and static outputs differ"
    executor.write("out", np.full(256, np.nan, np.float32))
    executor.capture(); executor.run()
    assert executor.read("out").tobytes() == static.tobytes(), "captured dynamic output differs"
    try:
        executor.write("x", np.zeros(3, np.float32))
        raise AssertionError("short write accepted")
    except Exception as error:
        assert "expects 1024 bytes" in str(error), error

with CommandExecutor.from_aim(bad) as broken:
    try:
        broken.prepare()
        raise AssertionError("module identity mismatch was accepted")
    except DevStatusError as error:
        assert "command 1 prepare" in str(error), error
print("dynamic executor equals the deployment session bit for bit; graph replay and refusals agree")
