from dataclasses import replace
import hashlib
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

from aginfer.compiler.fp8_precision import apply_fp8_recipe, quantize_weight_block, POLICY
from aginfer.constant_store import ConstantStore
from aginfer.source_manifest import build_source_manifest
from aginfer.errors import ValidationError
from aginfer.ir import DType, Device, Function, Op, Program, Region, TensorType, Value, attributes, dump_program
from aginfer.lowering import build_execution_schedule
from aginfer.providers.fp8 import lower_fp8
from aginfer.schema import CudaArch
from tests.helpers import write_safetensors


def fixture(name='family_a', bias=0.):
    def t(shape): return TensorType(DType.BF16, shape, device=Device.CUDA)
    x, w, b, y = (Value('x', t((1, 2, 128))), Value('w', t((128, 128))),
                  Value('b', t((128,))), Value('y', t((1, 2, 128))))
    return Program((Function(name, (x,), ('y',), Region((
        Op('constant_ref', (), (w,), attributes(namespace='model', name='w')),
        Op('constant', (), (b,), attributes(value=(bias,) * 128)),
        Op('linear', ('x', 'w', 'b'), (y,)),))),), name)


def recipe(p):
    return dict(schema=POLICY, program_sha256=hashlib.sha256(dump_program(p).encode()).hexdigest(),
                sites=[dict(function=p.entry, output='y')])


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'optional offline NumPy quantization extra')
class Fp8PrecisionTests(unittest.TestCase):
    def test_rne_sign_zero_scale_and_nonfinite(self):
        values = [0x3f80] * (128 * 128)
        values[:7] = [0x43e0, 0x3f88, 0x3f98, 0x8000, 0xbf80, 0, 0x3f80]
        w, s = quantize_weight_block(struct.pack('<16384H', *values), 128)
        self.assertEqual(s, struct.pack('<f', 1.))
        self.assertEqual(w[:7], bytes([0x7e, 0x38, 0x3a, 0x80, 0xb8, 0, 0x38]))
        w, s = quantize_weight_block(bytes(32768), 128)
        self.assertEqual(w, bytes(16384)); self.assertEqual(s, struct.pack('<f', 1.))
        for code in (0x7f80, 0x7fc0):
            with self.assertRaisesRegex(ValidationError, 'finite'):
                quantize_weight_block(struct.pack('<H', code) + bytes(32766), 128)

    def test_selected_sites_lower_and_stream_across_two_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_safetensors(root / 'model.safetensors', {'w': ('BF16', [128,128], b'\x80\x3f' * 16384)})
            source = ConstantStore(build_source_manifest(root))
            for name in ('family_a', 'unrelated_family_b'):
                p = fixture(name)
                result, constants, report = apply_fp8_recipe(p, source, recipe(p))
                lowered = lower_fp8(build_execution_schedule(result), target_arch=CudaArch.SM120)
                self.assertEqual(len(lowered.commands), 2)
                self.assertEqual(result.functions[0].inputs, p.functions[0].inputs)
                self.assertEqual(result.functions[0].outputs, p.functions[0].outputs)
                self.assertEqual(len(report['static_sites']), 1)
                for op in result.functions[0].body.ops:
                    if op.opcode == 'constant_ref':
                        ns, key = op.attribute('namespace'), op.attribute('name')
                        data = b''.join(constants.iter_chunks(ns, key, chunk_size=17))
                        self.assertEqual(len(data), constants.tensor(ns, key).byte_length)

    def test_stale_missing_duplicate_and_nonzero_bias_refused(self):
        p = fixture(); r = recipe(p)
        for bad in (dict(r, program_sha256='0'*64), dict(r, sites=[]),
                    dict(r, sites=r['sites']*2), dict(r, sites=[dict(function=p.entry, output='missing')])):
            with self.assertRaises(ValidationError): apply_fp8_recipe(p, None, bad)
        for bias in (1., -0.):
            p = fixture(bias=bias)
            with self.assertRaisesRegex(ValidationError, 'zero bias'):
                apply_fp8_recipe(p, None, recipe(p))
