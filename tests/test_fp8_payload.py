import struct
import unittest
from dataclasses import replace
from aginfer.errors import FormatError, ValidationError
from aginfer.ir import DType, Op, Region, verify_program
from aginfer.lowering import build_execution_schedule, build_memory_plan
from aginfer.providers.fp8 import Fp8Payload
from tests.make_fp8_aim_fixture import program


class Fp8PayloadTests(unittest.TestCase):
    def test_binary_and_all_reserved_bytes(self):
        for kind in (1,2,3):
            p=Fp8Payload(kind,50,256 if kind==1 else 0,384)
            self.assertEqual(p,Fp8Payload.from_bytes(p.to_bytes()))
            for offset in range(32,128):
                bad=bytearray(p.to_bytes());bad[offset]=1
                with self.assertRaises((FormatError,ValidationError)): Fp8Payload.from_bytes(bad)
        for args in ((True,1,128,128),(1,0,128,128),(1,1,127,128),(2,1,128,128),(3,1,0,129)):
            with self.assertRaises(ValidationError): Fp8Payload(*args)
        for off,val in ((8,2),(12,100),(16,4)):
            bad=bytearray(Fp8Payload(1,1,128,128).to_bytes());struct.pack_into('<I',bad,off,val)
            with self.assertRaises((FormatError,ValidationError)): Fp8Payload.from_bytes(bad)

    def test_ir_memory_and_scale_contracts(self):
        for m,n,k in ((1,128,128),(50,256,384),(129,128,256)):
            p=program(m,n,k);verify_program(p)
            s=build_execution_schedule(p);mem=build_memory_plan(s)
            q=next(v for v in s.values if v.type.dtype=='f8_e4m3' and v.type.shape==(m,k))
            self.assertEqual(mem.allocations[q.value_id].byte_size,m*k)
        p=program();f=p.functions[0];quant,gemm=f.body.ops
        bad=replace(gemm,inputs=('q','w','sw','sa'))
        with self.assertRaises(ValidationError): verify_program(replace(p,functions=(replace(f,body=Region((quant,bad))),)))
        bad=Op('add',('q','q'),(replace(quant.outputs[0],value_id='sum'),))
        with self.assertRaises(ValidationError): verify_program(replace(p,functions=(replace(f,body=Region((quant,bad,gemm))),)))
        self.assertFalse(DType.F8_E4M3.is_float)  # storage cannot silently use generic floating math
