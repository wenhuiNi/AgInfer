import struct
import unittest
import tempfile
from pathlib import Path
from dataclasses import replace
from aginfer.errors import FormatError, ValidationError
from aginfer.ir import DType, Op, Region, verify_program
from aginfer.lowering import build_execution_schedule, build_memory_plan
from aginfer.providers.fp8 import Fp8Payload, lower_fp8
from aginfer.aim import AimReader
from aginfer.executable import parse_executable_plan, ExecutableValueRegion, ExecutableDType
from aginfer.schema import CudaArch
from tests.helpers import fake_cubin
from tests.make_fp8_aim_fixture import program, write_resident_fixture


class Fp8PayloadTests(unittest.TestCase):
    def test_lowering_exact_forms_and_arch_refusal(self):
        for m,n,k in ((1,128,128),(50,256,384),(129,128,256)):
            schedule=build_execution_schedule(program(m,n,k))
            lowered=lower_fp8(schedule,target_arch=CudaArch.SM120)
            self.assertEqual(len(lowered.commands),2)
            self.assertEqual(len(lowered.capabilities),2)
            self.assertEqual([c.opcode for c in lowered.capabilities],
                             ['fp8_block_quantize','fp8_block_gemm'])
            self.assertTrue(all(c.supports_capture and c.provider_id==6 for c in lowered.capabilities))
            with self.assertRaises(ValidationError): lower_fp8(schedule,target_arch=CudaArch.SM89)

    def test_streaming_resident_fp8_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);module=root/'kernel.cubin';path=root/'resident.aim'
            module.write_bytes(fake_cubin('sm120'))
            write_resident_fixture(module,path)
            info=AimReader.read(path,verify_executable_plans=True)
            variant=info.select_variant(CudaArch.SM120)
            data=path.read_bytes()
            plan=parse_executable_plan(data[variant.plan.offset:variant.plan.offset+variant.plan.size])
            self.assertEqual(len(plan.ports),2)  # weights/scales are no longer input ports
            self.assertEqual(len(plan.command_stream.commands),2)
            resident=[v for v in plan.values if v.region==ExecutableValueRegion.WEIGHTS]
            self.assertEqual(len(resident),2)
            self.assertEqual({v.dtype for v in resident},{ExecutableDType.F8_E4M3,ExecutableDType.F32})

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
