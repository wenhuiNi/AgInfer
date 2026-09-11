from dataclasses import replace
import unittest
from aginfer.errors import ValidationError
from aginfer.ir import DType, Device, Function, Op, Program, Region, TensorType, Value, attributes
from aginfer.lowering import (build_execution_schedule, build_memory_plan, CommandPlacement,
    ProviderCommand, CommandOperand, CommandTag, OperandAccess, assemble_command_stream)
from aginfer.lowering.memory import replan_memory_for_commands
from aginfer.lowering.coallocate import allocate_coalesced
from aginfer.compiler.packed_linears import pack_shared_linears
from aginfer.providers.packed_linear import PackedLinearPayload
from aginfer.schema import CudaArch
from tests.test_packed_linears import linear


def direct_fixture(calls, chained=False):
    t=TensorType(DType.F32,(4,16),device=Device.CUDA)
    w=TensorType(DType.F32,(16,16),device=Device.CUDA)
    b=TensorType(DType.F32,(16,),device=Device.CUDA)
    ops=(Op('constant_ref',(),(Value('w',w),),attributes(namespace='fixture',name='weight')),
         Op('constant',(),(Value('b',b),),attributes(value=tuple(float(i) for i in range(16)))),
         Op('gelu',('x',),(Value('h',t),),attributes(approximation='tanh')),
         Op('linear',('h','w','b'),(Value('z',t),)),
         Op('gelu',('z',),(Value('y',t),),attributes(approximation='tanh')))
    if chained:
        ops=ops[:-1]+(Op('gelu',('z',),(Value('bridge',t),),attributes(approximation='tanh')),
             Op('linear',('bridge','w','b'),(Value('z2',t),)),
             Op('gelu',('z2',),(Value('y',t),),attributes(approximation='tanh')))
    program=Program((Function('tower',(Value('x',t),),('y',),Region(ops)),
        Function('main',tuple(Value(f'x{i}',t) for i in range(calls)),tuple(f'y{i}' for i in range(calls)),
            Region(tuple(Op('call',(f'x{i}',),(Value(f'y{i}',t),),attributes(callee='tower',repeat=1)) for i in range(calls))))),'main')
    s=build_execution_schedule(program);m=build_memory_plan(s)
    ps=tuple(CommandPlacement(op.execution_index,(op.execution_index,),ProviderCommand(
        CommandTag.CUBLASLT_MATMUL if op.opcode=='linear' else CommandTag.CUDA_KERNEL,
        1 if op.opcode=='linear' else 2,1,0,'1'*64,
        tuple(CommandOperand(v,OperandAccess.READ) for v in op.inputs)+
        tuple(CommandOperand(v,OperandAccess.WRITE) for v in op.outputs),
        linear(4,16,16).to_bytes() if op.opcode=='linear' else b'fixture')) for op in s.ops)
    return s,m,pack_shared_linears(s,ps,(PackedLinearPayload(calls,linear(4*calls,16,16),True),))[0]


class DirectRowsTests(unittest.TestCase):
    def test_two_direct_regions_keep_distinct_live_slices(self):
        s,m,ps=direct_fixture(3,chained=True)
        plan=replan_memory_for_commands(s,m,ps)
        stream=assemble_command_stream(s,plan,ps,target_arch=CudaArch.SM120)
        fused=[c for c in stream.commands if c.payload.startswith(b'AIBLM1')]
        self.assertEqual(len(fused),2)
        for c in fused:
            for group in (c.operands[:3],c.operands[5:]):
                offsets=[plan.allocations[o.value_id].offset for o in group]
                self.assertEqual(offsets,[offsets[0]+i*256 for i in range(3)])
        for i,a in enumerate(plan.intervals):
            for b in plan.intervals[i+1:]:
                if a.start<=b.end and b.start<=a.end:
                    self.assertFalse(a.offset<b.offset+b.allocation_bytes and b.offset<a.offset+a.allocation_bytes)

    def test_contiguous_replanned_slices_and_union_lifetimes(self):
        for count in (2,3,8):
            s,m,ps=direct_fixture(count)
            plan=replan_memory_for_commands(s,m,ps)
            self.assertEqual(plan,replan_memory_for_commands(s,m,tuple(reversed(ps))))
            stream=assemble_command_stream(s,plan,ps,target_arch=CudaArch.SM120)
            c=next(c for c in stream.commands if c.payload.startswith(b'AIBLM1'))
            intervals={i.value_id:i for i in plan.intervals}
            for group in (c.operands[:count],c.operands[count+2:]):
                iv=[intervals[o.value_id] for o in group]
                self.assertEqual([i.offset for i in iv],[iv[0].offset+256*j for j in range(count)])
                self.assertEqual(len({(i.start,i.end) for i in iv}),1)
            for i,a in enumerate(plan.intervals):
                for b in plan.intervals[i+1:]:
                    if a.start<=b.end and b.start<=a.end:
                        self.assertFalse(a.offset<b.offset+b.allocation_bytes and b.offset<a.offset+a.allocation_bytes)
            # Replanning a complete command plan uses a base plan with external
            # outputs; callers must keep the original SSA allocation contract.
            bad=replace(m,alignment=512)
            with self.assertRaises(ValidationError):replan_memory_for_commands(s,bad,ps)

    def test_reservations_cover_not_yet_written_slices(self):
        pending=[(0,0,2,256),(3,1,5,256),(1,2,4,256)]
        placed,_,_=allocate_coalesced(pending,((0,1),),256)
        p={i[1]:i for i in placed}
        self.assertEqual(p[1][4],p[0][4]+256)
        self.assertEqual((p[0][0],p[0][2],p[1][0],p[1][2]),(0,5,0,5))
        self.assertGreaterEqual(p[2][4],512)
        for groups in (((0,0),),((0,1),(1,2)),((0,3),)):
            with self.assertRaises(ValidationError):allocate_coalesced(pending,groups,256)

    def test_external_and_partial_slices_fail_closed(self):
        s,m,ps=direct_fixture(3)
        index=next(i for i,p in enumerate(ps) if p.command.provider_id==1)
        c=ps[index].command
        for operand in (replace(c.operands[0],byte_offset=4),
                        replace(c.operands[0],value_id=s.entry_inputs[0][1])):
            bad=list(ps);bad[index]=replace(ps[index],command=replace(c,operands=(operand,)+c.operands[1:]))
            with self.assertRaises(ValidationError):replan_memory_for_commands(s,m,bad)

    def test_alias_duplicate_state_and_misaligned_layout_refuse(self):
        from aginfer.lowering.coallocate import direct_row_groups
        from aginfer.lowering.memory import AllocationRegion
        s,m,ps=direct_fixture(3)
        allocations={a.value_id:a for a in m.allocations}
        roots=list(range(len(s.values)))
        c=next(p.command for p in ps if p.command.provider_id==1)
        a,b=(o.value_id for o in c.operands[:2])
        for region in (AllocationRegion.STATE,AllocationRegion.EXTERNAL):
            changed=dict(allocations);changed[a]=replace(changed[a],region=region)
            with self.assertRaises(ValidationError):direct_row_groups(ps,roots,changed)
        changed=dict(allocations);changed[a]=replace(changed[a],byte_size=512)
        with self.assertRaises(ValidationError):direct_row_groups(ps,roots,changed)
        # Two logical inputs aliasing one root cannot be given disjoint slices.
        roots[b]=a
        groups=direct_row_groups(ps,roots,allocations)
        with self.assertRaises(ValidationError):
            allocate_coalesced([(0,i,1,256) for g in groups for i in g],groups,256)


if __name__=='__main__':unittest.main()
