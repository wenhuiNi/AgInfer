from dataclasses import replace
import unittest
from aginfer.ir import DType, Device, Function, Op, Program, Region, TensorType, Value, attributes
from aginfer.lowering import (build_execution_schedule, build_memory_plan,
    placements_from_partial_lowering, assemble_command_stream)
from aginfer.lowering.memory import replan_memory_for_commands, AllocationRegion
from aginfer.providers.fp8 import lower_fp8, Fp8Payload
from aginfer.providers.gelu_mul import lower_gelu_mul
from aginfer.providers.fp8_fusion import fuse_fp8_gelu_mul
from aginfer.schema import CudaArch


def fixture(m=2, k=128, exported=None, reverse=False):
    def t(dtype, shape): return TensorType(dtype, shape, device=Device.CUDA)
    packed = Value('packed', t(DType.BF16, (1,m,2*k)))
    def v(name): return Value(name, t(DType.BF16, (1,m,k)))
    q, s = Value('q', t(DType.F8_E4M3, (m,k))), Value('s', t(DType.F32, (m,k//128)))
    ops = (Op('slice', ('packed',), (v('gate'),), attributes(axis=2,start=0,stop=k)),
           Op('slice', ('packed',), (v('up'),), attributes(axis=2,start=k,stop=2*k)),
           Op('gelu', ('gate',), (v('g'),), attributes(approximation='tanh')),
           Op('mul', ('up','g') if reverse else ('g','up'), (v('mul'),)),
           Op('reshape', ('mul',), (Value('flat', t(DType.BF16,(m,k))),), attributes(shape=(m,k))),
           Op('fp8_block_quantize', ('flat',), (q,s), attributes(producer='bf16')))
    return Program((Function('generic', (packed,), ('q','s') + ((exported,) if exported else ()), Region(ops)),), 'generic')


class Fp8FusionTests(unittest.TestCase):
    def lower(self, p):
        schedule = build_execution_schedule(p)
        lowered = dict(fp8=lower_fp8(schedule,target_arch=CudaArch.SM120),
                       gelu_mul=lower_gelu_mul(schedule,64000,'6'*64, target_arch=CudaArch.SM120,packed=True))
        fuse_fp8_gelu_mul(schedule,lowered)
        return schedule,lowered

    def test_fuses_views_and_reclaims_materialized_activation(self):
        for m,k in ((2,128),(50,4096),(968,16384)):
            for reverse in (False,True):
                s,l = self.lower(fixture(m,k,reverse=reverse))
                self.assertNotIn('gelu_mul',l)
                self.assertEqual(Fp8Payload.from_bytes(l['fp8'].commands[0].command.payload).kind,3)
                placements=placements_from_partial_lowering(s,l['fp8'])
                self.assertEqual(placements[0].covered_execution_indices,(0,1,2,3,5))
                memory=replan_memory_for_commands(s,build_memory_plan(s),placements)
                for op in s.ops[:5]:
                    allocation=memory.allocations[op.outputs[0]]
                    while allocation.region==AllocationRegion.ALIAS:
                        allocation=memory.allocations[allocation.alias_of]
                    self.assertEqual(allocation.region,AllocationRegion.UNUSED)
                stream=assemble_command_stream(s,memory,placements,target_arch=CudaArch.SM120)
                self.assertEqual(len(stream.commands),1)

    def test_exported_intermediate_is_not_removed(self):
        for exported in ('gate','up','mul','flat'):
            _,l=self.lower(fixture(exported=exported))
            self.assertIn('gelu_mul',l)
            self.assertEqual(Fp8Payload.from_bytes(l['fp8'].commands[0].command.payload).kind,2)

    def test_shared_view_and_missing_compile_prerequisites(self):
        from aginfer.compiler.pipeline import compile_source
        from aginfer.errors import ValidationError
        p=fixture(); f=p.functions[0]; quant=f.body.ops[-1]
        extra=replace(quant,outputs=tuple(replace(v,value_id=v.value_id+'2') for v in quant.outputs))
        p=replace(p,functions=(replace(f,body=Region(f.body.ops+(extra,)),outputs=f.outputs+('q2','s2')),))
        _,l=self.lower(p)
        self.assertEqual(len(l['fp8'].commands),2)
        self.assertTrue(all(Fp8Payload.from_bytes(c.command.payload).kind==2 for c in l['fp8'].commands))
        with self.assertRaisesRegex(ValidationError,'requires'):
            compile_source('missing',output='missing',cubin_path='missing',
                kernel_record_path='missing',algorithms_path='missing',fuse_fp8_producers=True)
