from dataclasses import replace
import unittest

from aginfer.compiler.projection_fusion import fuse_projections, FusionConstantView, DerivedTensor, NAMESPACE
from aginfer.compiler.verify import decode_command_payload
from aginfer.errors import FormatError, ValidationError
from aginfer.ir import DType, Device, Function, Op, Program, Region, TensorType, Value, attributes, dump_program
from aginfer.lowering import build_execution_schedule, placements_from_partial_lowering
from aginfer.providers.projection_split import ProjectionSplitPayload, ProjectionSplitProblem, lower_projection_splits
from aginfer.providers.gelu_mul import lower_gelu_mul
from aginfer.schema import CudaArch


def projection_program(rows=50, widths=(32, 8, 8), bias=0.0, dtype=DType.BF16, name='main'):
    def tensor(shape):
        return TensorType(dtype, shape, device=Device.CUDA)
    ops = []
    for i, width in enumerate(widths):
        ops.extend((
            Op('constant_ref', (), (Value(f'w{i}', tensor((width, 16))),), attributes(namespace='weights', name=f'w{i}')),
            Op('constant', (), (Value(f'b{i}', tensor((width,))),), attributes(value=(bias,) * width)),
            Op('linear', ('x', f'w{i}', f'b{i}'), (Value(f'y{i}', tensor((1, rows, width))),)),
        ))
    return Program((Function(name, (Value('x', tensor((1, rows, 16))),),
                             tuple(f'y{i}' for i in range(len(widths))), Region(tuple(ops))),), name)


class ProjectionFusionTests(unittest.TestCase):
    def test_f32_widened_weights_and_nonzero_bias_packing(self):
        p = projection_program(rows=256, dtype=DType.F32)
        f = p.functions[0]; ops=[]
        for op in f.body.ops:
            if op.opcode in ('constant_ref', 'constant'):
                out=op.outputs[0]
                raw=Value(out.value_id+'.source',replace(out.type,dtype=DType.BF16))
                ops += [Op('constant_ref',(),(raw,),attributes(namespace='weights',name=out.value_id)),
                        Op('cast',(raw.value_id,),(out,),attributes(dtype='f32'))]
            else:
                ops.append(op)
        p=replace(p,functions=(replace(f,body=Region(tuple(ops))),))
        self.assertFalse(fuse_projections(p).groups)
        fused=fuse_projections(p,f32_qkv=True)
        self.assertEqual(len(fused.groups),1)
        self.assertEqual(fused.program.functions[0].outputs,f.outputs)
        self.assertEqual(sum(op.opcode=='linear' for op in fused.program.functions[0].body.ops),1)
        bias_spec=next(s for s in fused.constants.values() if len(s['shape'])==1)
        self.assertEqual([s['name'] for s in bias_spec['parts']],['b0','b1','b2'])
        self.assertNotIn('zero',bias_spec)
        split=lower_projection_splits(build_execution_schedule(fused.program),64000,'6'*64, target_arch=CudaArch.SM120)
        self.assertEqual(len(split.commands),1)
        payload=decode_command_payload(split.commands[0].command)
        self.assertEqual(payload.problem.dtype,'f32')
        self.assertEqual(payload.to_bytes()[:8],b'AIPSF1\0\0')
        self.assertEqual(ProjectionSplitPayload.from_bytes(payload.to_bytes()),payload)
        # Direct F32 parameters or literal biases are not widened BF16 sources.
        self.assertFalse(fuse_projections(projection_program(rows=256,dtype=DType.F32),f32_qkv=True).groups)
        class Source:
            namespaces=('weights',)
            def tensor(self,namespace,name):
                w=(32,8,8)[int(name[-1])]; shape=(w,) if name[0]=='b' else (w,16)
                return DerivedTensor('BF16',shape,w*2 if name[0]=='b' else w*32)
            def iter_chunks(self,namespace,name,*,chunk_size):
                data=bytes([int(name[-1])+1])*self.tensor(namespace,name).byte_length
                for i in range(0,len(data),chunk_size):yield data[i:i+chunk_size]
        view=FusionConstantView(Source(),fused.constants)
        bias_name=next(n for n,s in fused.constants.items() if s is bias_spec)
        self.assertEqual(b''.join(view.iter_chunks(NAMESPACE,bias_name,chunk_size=7)),bytes([1])*64+bytes([2])*16+bytes([3])*16)

    def test_prefill_narrow_pair_leaves_wider_projection_independent(self):
        for name in ('decoder', 'cross_attention'):
            for widths in ((32, 8, 8), (8, 32, 8), (8, 8, 32)):
                p = projection_program(rows=968, widths=widths, name=name)
                fused = fuse_projections(p, prefill_kv=True)
                self.assertEqual(len(fused.groups), 1)
                self.assertEqual(fused.groups[0]['widths'], [8, 8])
                f = fused.program.functions[0]
                self.assertEqual(f.outputs, p.functions[0].outputs)
                original = p.functions[0].body.ops[widths.index(32)*3+2]
                self.assertIn(original, f.body.ops)
                self.assertEqual(sum(op.opcode == 'linear' for op in f.body.ops), 2)
                split = lower_projection_splits(build_execution_schedule(fused.program), 64000, '6'*64, target_arch=CudaArch.SM120)
                self.assertEqual(len(split.commands), 1)
                self.assertEqual(len(split.commands[0].command.operands), 3)
                self.assertEqual(decode_command_payload(split.commands[0].command).problem.widths, (8, 8))
                # A dead wider output must not be introduced into packed weights.
                p = replace(p, functions=(replace(p.functions[0], outputs=tuple(
                    x for i, x in enumerate(p.functions[0].outputs) if widths[i] != 32)),))
                packed = fuse_projections(p, prefill_kv=True)
                self.assertTrue(all(s['shape'][0] == 16 for s in packed.constants.values()))
        for widths in ((8,8,8), (16,16,8), (32,16,8)):
            self.assertFalse(fuse_projections(projection_program(rows=968,widths=widths),prefill_kv=True).groups)
        for kwargs in ({'rows':2049}, {'dtype':DType.F32,'rows':968}, {'bias':1.0,'rows':968}):
            self.assertFalse(fuse_projections(projection_program(**kwargs),prefill_kv=True).groups)
        with self.assertRaises(ValidationError):
            fuse_projections(projection_program(),prefill_qkv=True,prefill_kv=True)

    def test_two_way_split_payload_is_distinct_and_canonical(self):
        p = ProjectionSplitPayload(ProjectionSplitProblem(CudaArch.SM120, 968, (256, 256)), 64000, '6'*64)
        data = p.to_bytes()
        self.assertEqual(data[:8], b'AIPSP2\0\0')
        self.assertEqual(ProjectionSplitPayload.from_bytes(data), p)
        for index in (0,8,10,12,18,20,24,28,32,72,127):
            bad=bytearray(data);bad[index]^=1
            # Rows and module bytes have valid alternate encodings; corrupt
            # these to an explicitly unsupported value instead.
            if index==32: bad[32:40]=bytes(8)
            with self.subTest(index=index), self.assertRaises(FormatError):
                ProjectionSplitPayload.from_bytes(bad)

    def test_opt_in_prefill_qkv_preserves_outputs_and_lowers_split(self):
        for name, widths in (('decoder', (32, 8, 8)), ('diffusion', (16, 16, 16))):
            for rows in (129, 968, 2048):
                p = projection_program(rows=rows, widths=widths, name=name)
                self.assertFalse(fuse_projections(p).groups)
                fused = fuse_projections(p, prefill_qkv=True)
                self.assertEqual(len(fused.groups), 1)
                self.assertEqual(fused.program.functions[0].outputs, p.functions[0].outputs)
                self.assertEqual(fused.program.functions[0].inputs, p.functions[0].inputs)
                split = lower_projection_splits(build_execution_schedule(fused.program), 64000, '6' * 64, target_arch=CudaArch.SM120)
                self.assertEqual(len(split.commands), 1)
                self.assertEqual(decode_command_payload(split.commands[0].command).problem.rows, rows)
        for kwargs in ({'rows': 2049}, {'rows': 968, 'dtype': DType.F32},
                       {'rows': 968, 'bias': 1.0}, {'rows': 968, 'bias': -0.0}):
            p = projection_program(**kwargs)
            self.assertEqual(fuse_projections(p, prefill_qkv=True).program, p)

    def test_prefill_ffn_rows_and_exclusive_packed_activation(self):
        for rows in (129,968,2048,2049):
            p=projection_program(rows=rows,widths=(16384,16384))
            f=p.functions[0];t=f.body.ops[-1].outputs[0].type
            ops=f.body.ops+(
                Op('gelu',('y0',),(Value('act',t),),attributes(approximation='tanh')),
                Op('mul',('act','y1'),(Value('out',t),)))
            p=replace(p,functions=(replace(f,outputs=('out',),body=Region(ops)),))
            fused=fuse_projections(p,ffn=True)
            if rows>2048:
                self.assertFalse(fused.groups);continue
            self.assertEqual(len(fused.groups),1)
            self.assertEqual(fused.groups[0]['rows'],rows)
            s=build_execution_schedule(fused.program)
            lowered=lower_gelu_mul(s,64000,'6'*64, target_arch=CudaArch.SM120,packed=True)
            payload=decode_command_payload(lowered.commands[0].command)
            self.assertEqual(payload.problem.packed_width,16384)
            self.assertEqual(payload.problem.numel,rows*16384)
            self.assertTrue(payload.problem.packed_tiled)
            self.assertEqual(len(lowered.commands[0].command.operands),2)
            exposed=replace(p,functions=(replace(p.functions[0],outputs=('out','y0')),))
            self.assertFalse(fuse_projections(exposed,ffn=True).groups)
        self.assertFalse(fuse_projections(projection_program(rows=968),ffn=True).groups)

    def test_ffn_gate_up_merge_and_packed_activation(self):
        for reverse in (False, True):
            p = projection_program(widths=(32, 32))
            f = p.functions[0]; t = f.body.ops[-1].outputs[0].type
            gate, up = ('y1', 'y0') if reverse else ('y0', 'y1')
            ops = f.body.ops + (Op('gelu', (gate,), (Value('act', t),), attributes(approximation='tanh')),
                                Op('mul', ('act', up), (Value('out', t),)))
            p = replace(p, functions=(replace(f, outputs=('out',), body=Region(ops)),))
            fused = fuse_projections(p, qkv=False, ffn=True)
            self.assertEqual(len(fused.groups), 1)
            self.assertEqual(fused.groups[0]['widths'], [32, 32])
            weight = fused.constants[fused.groups[0]['weight']]
            self.assertEqual(weight['parts'][0]['name'], 'w1' if reverse else 'w0')
            s = build_execution_schedule(fused.program)
            lowered = lower_gelu_mul(s, 64000, '6' * 64, target_arch=CudaArch.SM120, packed=True)
            self.assertEqual(len(lowered.commands), 1)
            command = lowered.commands[0]
            self.assertEqual(len(command.fused_execution_indices), 4)
            self.assertEqual(len(command.command.operands), 2)
            self.assertEqual(len(lower_projection_splits(s, 64000, '6'*64, target_arch=CudaArch.SM120).commands), 1)
            self.assertFalse(lower_projection_splits(s, 64000, '6'*64, target_arch=CudaArch.SM120,
                excluded=command.fused_execution_indices).commands)
            self.assertEqual(decode_command_payload(command.command).problem.packed_width, 32)
            # Original gate, up and activated values must not escape this seam.
            for name in ('act', gate, up):
                exposed = replace(p, functions=(replace(p.functions[0], outputs=('out', name)),))
                self.assertFalse(fuse_projections(exposed, qkv=False, ffn=True).groups)

    def test_two_unrelated_projections_are_not_ffn(self):
        self.assertFalse(fuse_projections(projection_program(widths=(32, 32)), ffn=True).groups)
        self.assertFalse(fuse_projections(projection_program(), qkv=False, ffn=True).groups)

    def test_shared_input_fusion_preserves_outputs_and_is_deterministic(self):
        for name, widths in (('decoder', (32, 8, 8)), ('diffusion', (16, 16, 16))):
            p = projection_program(name=name, widths=widths)
            fused = fuse_projections(p)
            self.assertEqual(len(fused.groups), 1)
            self.assertEqual(fused.program.functions[0].outputs, p.functions[0].outputs)
            self.assertEqual(sum(op.opcode == 'linear' for op in fused.program.functions[0].body.ops), 1)
            self.assertEqual(dump_program(fused.program), dump_program(fuse_projections(p).program))
            with self.assertRaises(ValidationError):
                fuse_projections(fused.program)

    def test_negative_envelopes_preserve_program(self):
        for kwargs in ({'rows': 256}, {'dtype': DType.F32}, {'bias': 1.0}, {'bias': -0.0},
                       {'widths': (8, 8)}, {'widths': (8, 8, 8, 8)}, {'widths': (7, 8, 8)}):
            with self.subTest(kwargs=kwargs):
                p = projection_program(**kwargs)
                self.assertEqual(fuse_projections(p).program, p)

    def test_weight_packing_streams_original_bytes_in_channel_order(self):
        fused = fuse_projections(projection_program())
        class Source:
            namespaces = ('weights',)
            def tensor(self, namespace, name):
                width = (32, 8, 8)[int(name[-1])]
                return DerivedTensor('BF16', (width, 16), width * 32)
            def iter_chunks(self, namespace, name, *, chunk_size):
                data = bytes([int(name[-1]) + 1]) * self.tensor(namespace, name).byte_length
                for offset in range(0, len(data), chunk_size):
                    yield data[offset:offset + chunk_size]
        view = FusionConstantView(Source(), fused.constants)
        weight = fused.groups[0]['weight']
        self.assertEqual(b''.join(view.iter_chunks(NAMESPACE, weight, chunk_size=17)),
                         bytes([1]) * 1024 + bytes([2]) * 256 + bytes([3]) * 256)
        for name, spec in fused.constants.items():
            if spec.get('zero'):
                self.assertEqual(b''.join(view.iter_chunks(NAMESPACE, name, chunk_size=17)), bytes(96))
        with self.assertRaises(ValidationError):
            view.tensor(NAMESPACE, 'invalid')

    def test_separate_inputs_and_non_source_weights_are_not_fused(self):
        p = projection_program()
        f = p.functions[0]
        for separate_input in (True, False):
            ops = list(f.body.ops)
            inputs = f.inputs
            if separate_input:
                inputs += (replace(inputs[0], value_id='other'),)
                ops[-1] = replace(ops[-1], inputs=('other', 'w2', 'b2'))
            else:
                ops[0] = replace(ops[0], opcode='constant', attributes=attributes(value=(0.0,) * (32 * 16)))
            changed = replace(p, functions=(replace(f, inputs=inputs, body=Region(tuple(ops))),))
            self.assertEqual(fuse_projections(changed).program, changed)

    def test_split_requires_exclusive_complete_partition(self):
        p = fuse_projections(projection_program()).program
        f = p.functions[0]
        merged = next(op.outputs[0].value_id for op in f.body.ops if op.opcode == 'linear')
        exported = replace(p, functions=(replace(f, outputs=f.outputs + (merged,)),))
        self.assertFalse(lower_projection_splits(build_execution_schedule(exported), 64000, '6' * 64, target_arch=CudaArch.SM120).commands)
        ops = tuple(op for op in f.body.ops if not (op.opcode == 'slice' and op.outputs[0].value_id == 'y2'))
        partial = replace(p, functions=(replace(f, outputs=f.outputs[:2], body=Region(ops)),))
        self.assertFalse(lower_projection_splits(build_execution_schedule(partial), 64000, '6' * 64, target_arch=CudaArch.SM120).commands)

    def test_split_lowering_covers_three_slices_in_one_command(self):
        schedule = build_execution_schedule(fuse_projections(projection_program()).program)
        split = lower_projection_splits(schedule, 64000, '6' * 64, target_arch=CudaArch.SM120)
        self.assertEqual(len(split.commands), 1)
        command = split.commands[0]
        self.assertEqual(len(command.fused_execution_indices), 3)
        self.assertEqual(len(command.command.operands), 4)
        self.assertEqual(command.command.workspace_bytes, 0)
        self.assertFalse(command.command.capture_safe)
        self.assertEqual(decode_command_payload(command.command).problem.widths, (32, 8, 8))
        self.assertEqual(len(placements_from_partial_lowering(schedule, split)), 1)

    def test_split_payload_roundtrip_and_rejections(self):
        p = ProjectionSplitPayload(ProjectionSplitProblem(CudaArch.SM120, 50, (2048, 256, 256)), 64000, '6' * 64)
        data = p.to_bytes()
        self.assertEqual(len(data), 128)
        self.assertEqual(ProjectionSplitPayload.from_bytes(data), p)
        for rows in (129, 968, 2048):
            extended = replace(p, problem=replace(p.problem, rows=rows))
            self.assertEqual(ProjectionSplitPayload.from_bytes(extended.to_bytes()), extended)
        for offset in (0, 8, 10, 12, 18, 20, 72, 127):
            corrupted = bytearray(data)
            corrupted[offset] ^= 1 if offset == 20 else 128
            with self.subTest(offset=offset), self.assertRaises(FormatError):
                ProjectionSplitPayload.from_bytes(corrupted)
        for rows, widths in ((0, (8, 8, 8)), (2049, (8, 8, 8)), (1, (7, 8, 8)), (1, (65536, 8, 8))):
            with self.assertRaises(ValidationError):
                replace(p, problem=ProjectionSplitProblem(CudaArch.SM120, rows, widths))
