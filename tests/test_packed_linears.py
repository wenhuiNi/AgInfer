from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from aginfer.compiler.packed_linears import pack_shared_linears, read_packed_algorithms
from aginfer.compiler.verify import decode_command_payload
from aginfer.errors import FormatError, ValidationError
from aginfer.providers.cublaslt import CublasLtLinearPayload, CublasLtLinearProblem, CublasLtAlgorithm, CublasLtDType
from aginfer.providers.packed_linear import PackedLinearPayload
from aginfer.lowering import CommandTag, assemble_command_stream
from aginfer.lowering.memory import replan_memory_for_commands
from aginfer.schema import CudaArch
from tests.test_call_interleave import fixture


def linear(m=256,n=1152,k=4304,dtype=CublasLtDType.F32):
    f32=dtype==CublasLtDType.F32
    algo=CublasLtAlgorithm(21,20 if f32 else 11,7 if f32 else 1,1 if f32 else 0,0,0,9 if f32 else 20,0,0)
    return CublasLtLinearPayload(CublasLtLinearProblem(CudaArch.SM89,dtype,m,n,k),120805,
        algo,72*(m//256) if f32 else 0,256,256,256,256,256,2 if f32 else 1)


def lowered_fixture(**kwargs):
    s,m,ps=fixture(**kwargs)
    ps=tuple(replace(p,command=replace(p.command,tag=CommandTag.CUBLASLT_MATMUL,provider_id=1,
        payload=linear(4,4,4).to_bytes())) if s.ops[p.execution_index].opcode=='linear' else p for p in ps)
    return s,m,ps


# Original M256 algorithms of the SM89 baseline (vision down, attention output).
DOWN=linear()
ATTENTION_OUTPUT=replace(linear(k=1152),algorithm=CublasLtAlgorithm(21,15,1,0,0,0,12,0,0),workspace_bytes=0)


def merge_rows(p,batch):
    return replace(p,problem=replace(p.problem,m=p.problem.m*batch),workspace_bytes=p.workspace_bytes*batch)


class PackedLinearTests(unittest.TestCase):
    def test_sm89_direct_selection_keeps_sm89_original_algorithms(self):
        data=json.loads((Path(__file__).resolve().parents[1]/'examples/pi05-vision-direct-down-attn.sm89.json').read_text())
        # The M768 AlgoCheck workspaces (216 and 0 bytes) are three times the M256 ones.
        self.assertEqual(read_packed_algorithms(data),
            tuple(PackedLinearPayload(3,merge_rows(p,3),True) for p in (DOWN,ATTENTION_OUTPUT)))

    def test_wire_and_workspace(self):
        for batch in (2,3,8):
            for dtype in (CublasLtDType.F32,CublasLtDType.BF16):
                p=PackedLinearPayload(batch,linear(256*batch,dtype=dtype))
                self.assertEqual(len(p.to_bytes()),256)
                self.assertEqual(PackedLinearPayload.from_bytes(p.to_bytes()),p)
                self.assertEqual(p.output_offset%256,0)
                self.assertEqual(p.gemm_offset%256,0)
                direct=replace(p,direct_io=True)
                self.assertEqual(PackedLinearPayload.from_bytes(direct.to_bytes()),direct)
                self.assertEqual(direct.workspace_bytes,p.linear.workspace_bytes)
                for offset in (0,8,10,12,16,24,32,63,64,255):
                    bad=bytearray(p.to_bytes());bad[offset]^=128
                    with self.assertRaises((FormatError,ValidationError)):PackedLinearPayload.from_bytes(bad)
        for batch in (0,1,9,True):
            with self.assertRaises(ValidationError):PackedLinearPayload(batch,linear())
        with self.assertRaises(ValidationError):PackedLinearPayload(3,linear(257))
        with self.assertRaises(ValidationError):PackedLinearPayload(8,linear(8192,32768,32768))
        with self.assertRaises(ValidationError):PackedLinearPayload(3,linear(12,4,4),True)
        with self.assertRaises(ValidationError):PackedLinearPayload(3,linear(768),1)

    def test_fused_groups_dependencies_and_memory(self):
        for count in (2,3,8):
            s,m,ps=lowered_fixture(calls=count)
            selected=PackedLinearPayload(count,linear(4*count,4,4))
            packed,caps=pack_shared_linears(s,ps,(selected,))
            self.assertEqual(len(packed),count+2)
            fused=[p for p in packed if p.command.payload.startswith(b'AIBLM1')]
            self.assertEqual(len(fused),2)
            self.assertEqual(len(caps),1)
            for p in fused:
                self.assertEqual(len(p.command.operands),count*2+2)
                self.assertEqual(len(p.covered_execution_indices),count)
                self.assertEqual(decode_command_payload(p.command),selected)
            planned=replan_memory_for_commands(s,m,packed)
            stream=assemble_command_stream(s,planned,packed,target_arch=CudaArch.SM89)
            self.assertEqual(stream.workspace_bytes,selected.workspace_bytes)
            self.assertEqual(stream.commands[0],fused[0].command)
            self.assertEqual(stream.commands[-1],fused[-1].command)

    def test_ineligible_or_different_bias_or_compute_is_refused(self):
        selected=PackedLinearPayload(3,linear(12,4,4))
        for kwargs in ({'dependent':True},{'dynamic_weight':True}):
            s,_,ps=lowered_fixture(**kwargs)
            with self.assertRaises(ValidationError):pack_shared_linears(s,ps,(selected,))
        s,_,ps=lowered_fixture()
        bad=[]
        for p in ps:
            if s.ops[p.execution_index].invocation_id==3 and p.command.provider_id==1:
                o=p.command.operands
                p=replace(p,command=replace(p.command,operands=(o[0],o[1],o[0],o[3])))
            bad.append(p)
        with self.assertRaises(ValidationError):pack_shared_linears(s,bad,(selected,))
        selected=replace(selected,linear=replace(selected.linear,compute_mode=1))
        with self.assertRaisesRegex(ValidationError,'computation'):pack_shared_linears(s,ps,(selected,))

    def test_selection_canonical_and_cli(self):
        p=PackedLinearPayload(3,linear(768))
        data={'schema':'aginfer.packed-linear-algorithms.v1','payloads':[p.to_bytes().hex()]}
        self.assertEqual(read_packed_algorithms(data),(p,))
        with self.assertRaises(ValidationError):read_packed_algorithms(dict(data,payloads=data['payloads']*2))
        from aginfer.cli import main
        with patch('aginfer.compiler.pipeline.compile_source',return_value={}) as run:
            main(['compile','source','--output','out','--cubin','cubin','--kernel-build-record','record',
                '--algorithms','algorithms','--packed-linears','batch.json'])
            self.assertEqual(run.call_args.kwargs['packed_linears_path'],Path('batch.json'))


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--fixtures':
        root=Path(sys.argv[2]);root.mkdir(exist_ok=True)
        for name,batch,p in (('f32x2',2,DOWN),('f32x3',3,DOWN),('f32x8',8,DOWN),
                            ('f32attnx3',3,ATTENTION_OUTPUT),
                            ('bf16x2',2,linear(50,2560,1024,CublasLtDType.BF16))):
            merged=merge_rows(p,batch)
            (root/(name+'.original.bin')).write_bytes(p.to_bytes())
            (root/(name+'.packed.bin')).write_bytes(PackedLinearPayload(batch,merged).to_bytes())
            (root/(name+'.direct.bin')).write_bytes(PackedLinearPayload(batch,merged,True).to_bytes())
    else: unittest.main()
