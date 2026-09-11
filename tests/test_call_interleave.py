from dataclasses import replace
import unittest
from unittest.mock import patch

from aginfer.compiler.call_interleave import interleave_shared_calls
from aginfer.errors import ValidationError
from aginfer.ir import DType, Device, Function, Op, Program, Region, State, StateAccess, TensorType, Value, attributes
from aginfer.lowering import (build_execution_schedule, build_memory_plan, CommandPlacement,
    ProviderCommand, CommandOperand, CommandTag, OperandAccess, assemble_command_stream)
from aginfer.lowering.assemble import order_command_placements
from aginfer.lowering.memory import replan_memory_for_commands
from aginfer.schema import CudaArch


def fixture(dependent=False, name='shared_encoder', calls=3, dynamic_weight=False):
    t = TensorType(DType.F32, (1, 4, 4), device=Device.CUDA)
    w = TensorType(DType.F32, (4, 4), device=Device.CUDA)
    b = TensorType(DType.F32, (4,), device=Device.CUDA)
    ops = (() if dynamic_weight else (Op('constant_ref', (), (Value('w', w),),
        attributes(namespace='fixture', name='shared_weight')),)) + (
        Op('constant', (), (Value('b', b),), attributes(value=(0., 0., 0., 0.))),
        Op('linear', ('x', 'w', 'b'), (Value('h', t),)),
        Op('gelu', ('h',), (Value('g', t),), attributes(approximation='tanh')),
        Op('linear', ('g', 'w', 'b'), (Value('y', t),)))
    inputs = (Value('x', t),) + ((Value('w', w),) if dynamic_weight else ())
    main_inputs = tuple(Value(f'x{i}', t) for i in range(calls))
    if dynamic_weight: main_inputs += (Value('main_weight', w),)
    main_ops = tuple(Op('call',
        ((f'y{i-1}' if dependent and i else f'x{i}'),) + (('main_weight',) if dynamic_weight else ()),
        (Value(f'y{i}', t),), attributes(callee=name, repeat=1)) for i in range(calls))
    program = Program((Function(name, inputs, ('y',), Region(ops)),
        Function('main', main_inputs, tuple(f'y{i}' for i in range(calls)), Region(main_ops))), 'main')
    s = build_execution_schedule(program); m = build_memory_plan(s)
    ps = tuple(CommandPlacement(op.execution_index, (op.execution_index,),
        ProviderCommand(CommandTag.CUDA_KERNEL, 2, 1, 0, '1' * 64,
            tuple(CommandOperand(v, OperandAccess.READ) for v in op.inputs) +
            tuple(CommandOperand(v, OperandAccess.WRITE) for v in op.outputs), b'fixture')) for op in s.ops)
    return s, m, ps


class CallInterleaveTests(unittest.TestCase):
    def test_layer_major_preserves_payloads_coverage_and_replans_liveness(self):
        for name in ('shared_encoder', 'unrelated_dense_tower'):
            for count in (2, 3, 8):
                s, m, ps = fixture(name=name, calls=count)
                changed = interleave_shared_calls(s, ps)
                ordered = order_command_placements(s, m, changed)
                self.assertEqual([p.execution_index for p in ordered],
                                 [3 * call + op for op in range(3) for call in range(count)])
                self.assertEqual(tuple(p.command for p in changed), tuple(p.command for p in ps))
                self.assertEqual(tuple(p.covered_execution_indices for p in changed),
                                 tuple(p.covered_execution_indices for p in ps))
                planned = replan_memory_for_commands(s, m, changed)
                stream = assemble_command_stream(s, planned, changed, target_arch=CudaArch.SM120)
                self.assertEqual(stream.commands, tuple(p.command for p in ordered))
                # Every repeated value is simultaneously live now; old arena
                # offsets cannot simply be attached to a reordered stream.
                baseline = replan_memory_for_commands(s, m, ps)
                self.assertGreater(planned.arena_bytes, baseline.arena_bytes)
                self.assertNotEqual(planned.command_schedule_sha256, baseline.command_schedule_sha256)
                self.assertEqual(order_command_placements(s, planned, tuple(reversed(changed))), ordered)
                with self.assertRaisesRegex(ValidationError, 'once'):
                    interleave_shared_calls(s, changed)

    def test_dependency_priority_cannot_override_data_edges(self):
        s, m, ps = fixture(calls=2)
        forced = tuple(replace(p, scheduling_priority=len(ps)-i) for i, p in enumerate(ps))
        ordered = order_command_placements(s, m, forced)
        positions = {p.execution_index: i for i, p in enumerate(ordered)}
        for base in (0, 3):
            self.assertLess(positions[base], positions[base+1])
            self.assertLess(positions[base+1], positions[base+2])

    def test_nonindependent_dynamic_weights_and_group_bounds_refuse(self):
        for kwargs in ({'dependent': True}, {'dynamic_weight': True}, {'calls': 1}, {'calls': 9}):
            s, _, ps = fixture(**kwargs)
            self.assertEqual(interleave_shared_calls(s, ps), ps)

    def test_priority_cannot_move_state_write_across_a_read(self):
        t = TensorType(DType.F32, (4,), device=Device.CUDA)
        program = Program((Function('stateful', (Value('x', t), Value('y', t)), ('out',), Region((
            Op('state_write', ('x',), (), attributes(state='cache')),
            Op('state_read', (), (Value('old', t),), attributes(state='cache')),
            Op('silu', ('old',), (Value('out', t),)),
            Op('state_write', ('y',), (), attributes(state='cache'))))),), 'stateful',
            states=(State('cache', t, StateAccess.READ_WRITE),))
        s = build_execution_schedule(program); m = build_memory_plan(s)
        state = s.states[0][1]
        def placement(anchor, coverage, read, write, priority):
            return CommandPlacement(anchor, coverage,
                ProviderCommand(CommandTag.CUDA_KERNEL, 2, 1, 0, '1' * 64,
                    (CommandOperand(read, OperandAccess.READ), CommandOperand(write, OperandAccess.WRITE)),
                    b'fixture'), scheduling_priority=priority)
        ps = (placement(0, (0,), s.entry_inputs[0][1], state, 2),
              placement(2, (1, 2), s.ops[1].outputs[0], s.entry_outputs[0][1], 1),
              placement(3, (3,), s.entry_inputs[1][1], state, 0))
        self.assertEqual([p.execution_index for p in order_command_placements(s, m, ps)], [0, 2, 3])

    def test_mutable_unknown_nested_and_different_weight_cases_refuse(self):
        s, _, ps = fixture(calls=2)
        for opcode in ('state_read', 'state_write', 'future_side_effect'):
            bad = replace(s, ops=tuple(replace(op, opcode=opcode) if op.execution_index in (1, 4) else op for op in s.ops))
            self.assertEqual(interleave_shared_calls(bad, ps), ps)
        bad = replace(s, invocations=tuple(replace(i, parent_invocation=1) if i.invocation_id==2 else i for i in s.invocations))
        self.assertEqual(interleave_shared_calls(bad, ps), ps)
        bad = replace(s, ops=tuple(replace(op, invocation_id=0) if op.execution_index==2 else op for op in s.ops))
        self.assertEqual(interleave_shared_calls(bad, ps), ps)
        other = s.ops[3].inputs[2]
        bad = replace(s, ops=tuple(replace(op, inputs=(op.inputs[0], other, op.inputs[2])) if op.execution_index==3 else op for op in s.ops))
        self.assertEqual(interleave_shared_calls(bad, ps), ps)

    def test_unknown_provider_partial_and_inplace_are_not_reordered(self):
        s, _, ps = fixture(calls=2)
        command = ps[0].command
        for c in (replace(command, provider_id=99), replace(command, abi_minor=1),
                  replace(command, operands=(replace(command.operands[0], byte_offset=4), *command.operands[1:])),
                  replace(command, operands=(*command.operands[:-1], replace(command.operands[-1], access=OperandAccess.READ_WRITE)))):
            changed = (replace(ps[0], command=c), *ps[1:])
            self.assertEqual(interleave_shared_calls(s, changed), changed)
        for priority in (-1, True, 0.5):
            with self.assertRaises(ValidationError): replace(ps[0], scheduling_priority=priority)

    def test_cli_forwards_opt_in_only(self):
        from aginfer.cli import main
        with patch('aginfer.compiler.pipeline.compile_source', return_value={}) as compile_source:
            self.assertEqual(main(['compile', 'source', '--output', 'out', '--cubin', 'module',
                '--kernel-build-record', 'record', '--algorithms', 'algorithms', '--interleave-shared-calls']), 0)
            self.assertIs(compile_source.call_args.kwargs['interleave_shared_calls'], True)


if __name__ == '__main__': unittest.main()
