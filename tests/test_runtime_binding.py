import ctypes
import os
import unittest

from aginfer.errors import AgInferError
from aginfer import runtime


class RuntimeBindingTest(unittest.TestCase):
    def test_missing_library_is_a_clear_error(self):
        with self.assertRaisesRegex(AgInferError, "AGINFER_LIBRARY"):
            runtime.load_library("/nonexistent/libaginfer.so")

    def test_struct_layouts_match_c_api(self):
        self.assertEqual(ctypes.sizeof(runtime._TensorView), 56)
        self.assertEqual(ctypes.sizeof(runtime._PortInfo), 176)
        self.assertEqual(ctypes.sizeof(runtime._ExecutionInfo), 40)
        self.assertEqual(runtime._PortInfo.byte_size.offset, 32)
        self.assertEqual(runtime._PortInfo.diagnostic_name.offset, 168)

    def test_dtype_sizes(self):
        self.assertEqual([d.itemsize for d in runtime.DType], [4, 2, 2, 1, 4, 1])


if __name__ == "__main__":
    unittest.main()
