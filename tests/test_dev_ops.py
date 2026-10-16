import ctypes
import subprocess
import sys
import unittest

from aginfer.errors import AgInferError


class DevOpsBindingTest(unittest.TestCase):
    def test_buffer_layout_matches_header(self):
        from aginfer.dev import _DevBuffer
        self.assertEqual(ctypes.sizeof(_DevBuffer), 32)
        self.assertEqual(_DevBuffer.bytes.offset, 16)
        self.assertEqual(_DevBuffer.access.offset, 24)

    def test_missing_library_is_a_clear_error(self):
        from aginfer.dev import _load_dev
        with self.assertRaisesRegex(AgInferError, "AGINFER_DEV_LIBRARY"):
            _load_dev("/nonexistent/libaginfer_dev.so")

    def test_import_does_not_pull_in_torch(self):
        code = "import sys, aginfer.dev, aginfer.runtime; assert 'torch' not in sys.modules"
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
