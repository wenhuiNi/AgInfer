"""Offline layer-major ordering of independent, shared-weight pure calls.

This changes no command payload or arithmetic and is not a batched GEMM.
The normal dependency/state sorter and command-liveness planner still own
correctness. Matching uses invocation/SSA/constant identities, not model IDs.
"""
from collections import defaultdict
from dataclasses import replace

from ..errors import ValidationError
from ..lowering.command import OperandAccess
from ..lowering.schedule import ValueStorage

POLICY = 'independent-shared-constant-calls.layer-major.v1'
PURE_OPS = frozenset({'add', 'mul', 'cast', 'conv2d', 'gelu', 'silu', 'linear',
    'layer_norm', 'rms_norm', 'scaled_dot_product_attention', 'rope_default',
    'reshape', 'transpose', 'slice', 'concat', 'broadcast_in_dim'})


def interleave_shared_calls(schedule, placements):
    """Prioritize 2..8 contiguous leaf invocations of the same pure function.

    Refuse groups with cross-call inputs, state/unknown ops, dynamic weights,
    nested calls, partial/in-place commands or a preexisting scheduling policy.
    Values, source anchors, coverage and command payloads remain unchanged.
    """
    records = tuple(placements)
    if any(p.scheduling_priority is not None for p in records):
        raise ValidationError('shared-call interleaving must run once')
    by_invocation, groups, commands = defaultdict(list), defaultdict(list), defaultdict(list)
    for op in schedule.ops:
        by_invocation[op.invocation_id].append(op)
    parents = {i.parent_invocation for i in schedule.invocations}
    for inv in schedule.invocations:
        ops = by_invocation[inv.invocation_id]
        if (inv.invocation_id not in parents and inv.repeat_index == 0 and ops
                and all(op.opcode in PURE_OPS for op in ops)):
            groups[inv.function].append(inv.invocation_id)
    for index, p in enumerate(records):
        commands[schedule.ops[p.execution_index].invocation_id].append(index)

    def constant_root(value_id):
        # A cast/shape view does not turn a dynamic operand into a constant.
        seen = set()
        while value_id not in seen:
            seen.add(value_id)
            v = schedule.values[value_id]
            if v.storage == ValueStorage.CONSTANT:
                return value_id
            if v.producer is None:
                return None
            op = schedule.ops[v.producer]
            if op.opcode not in {'cast', 'reshape', 'transpose', 'broadcast_in_dim'} or len(op.inputs) != 1:
                return None
            value_id = op.inputs[0]
        return None

    priorities = {}
    for members in groups.values():
        if not 2 <= len(members) <= 8:
            continue
        members = sorted(members, key=lambda i: by_invocation[i][0].execution_index)
        member_set = set(members)
        first, last = by_invocation[members[0]][0].execution_index, by_invocation[members[-1]][-1].execution_index
        # Never move a group across an unrelated call or any host/state event.
        if any(op.invocation_id not in member_set for op in schedule.ops[first:last + 1]):
            continue
        signatures, weights = [], []
        independent = True
        for inv in members:
            ops = by_invocation[inv]
            signatures.append(tuple((op.site, op.opcode, op.attributes) for op in ops))
            linears = [op for op in ops if op.opcode == 'linear']
            weights.append(tuple(constant_root(op.inputs[1]) for op in linears))
            for op in ops:
                for value_id in op.inputs:
                    producer = schedule.values[value_id].producer
                    if producer is not None and schedule.ops[producer].invocation_id in member_set - {inv}:
                        independent = False
        if (not independent or not weights[0] or None in weights[0]
                or any(w != weights[0] for w in weights[1:])
                or any(s != signatures[0] for s in signatures[1:])):
            continue
        selected = [index for inv in members for index in commands[inv]]
        if not selected or any(
            records[index].command.provider_id not in (1, 2, 4, 5)
            or (records[index].command.abi_major, records[index].command.abi_minor) != (1, 0)
            or any(schedule.ops[i].invocation_id != schedule.ops[records[index].execution_index].invocation_id
                   for i in records[index].covered_execution_indices)
            or any(o.byte_offset or o.access == OperandAccess.READ_WRITE for o in records[index].command.operands)
            for index in selected
        ):
            continue
        site_rank = {op.site: rank for rank, op in enumerate(by_invocation[members[0]])}
        inv_rank = {inv: rank for rank, inv in enumerate(members)}
        def key(index):
            op = schedule.ops[records[index].execution_index]
            return site_rank[op.site], inv_rank[op.invocation_id]
        slots = sorted(records[index].execution_index for index in selected)
        for index, priority in zip(sorted(selected, key=key), slots):
            priorities[index] = priority
    return tuple(replace(p, scheduling_priority=priorities[index]) if index in priorities else p
                 for index, p in enumerate(records))
