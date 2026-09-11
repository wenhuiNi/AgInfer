"""Opt-in fixed row-packed GEMMs for independent shared-constant calls."""
from collections import defaultdict
import hashlib
from .call_interleave import interleave_shared_calls
from ..errors import ValidationError
from ..lowering.assemble import CommandPlacement
from ..lowering.capability import ProviderCapability
from ..lowering.command import CommandTag, CommandOperand, OperandAccess as A, ProviderCommand
from ..lowering.inventory import LoweringKind
from ..lowering.schedule import ValueStorage
from ..providers.cublaslt import CublasLtLinearPayload
from ..providers.packed_linear import PackedLinearPayload


def read_packed_algorithms(data):
    if (not isinstance(data, dict) or set(data) != {'schema', 'payloads'}
            or data['schema'] != 'aginfer.packed-linear-algorithms.v1'
            or not isinstance(data['payloads'], list) or not 1 <= len(data['payloads']) <= 32):
        raise ValidationError('invalid packed-linear algorithm selection')
    result = []
    for raw in data['payloads']:
        if not isinstance(raw, str) or len(raw) != 512:
            raise ValidationError('packed-linear selection requires canonical fixed payloads')
        try: payload = PackedLinearPayload.from_bytes(bytes.fromhex(raw))
        except ValueError as e: raise ValidationError('invalid packed-linear encoding') from e
        if payload.to_bytes().hex() != raw: raise ValidationError('noncanonical packed-linear encoding')
        result.append(payload)
    keys = [(p.batch, p.problem) for p in result]
    if len(set(keys)) != len(keys): raise ValidationError('duplicate packed-linear selection')
    return tuple(result)


def pack_shared_linears(schedule, placements, selections):
    records = tuple(placements)
    # Reuse the existing conservative independence/purity/constant-weight
    # proof. Its priorities are not applied; fused operands determine order.
    eligible = interleave_shared_calls(schedule, records)
    groups = defaultdict(list)
    for index, p in enumerate(eligible):
        op = schedule.ops[p.execution_index]
        if (p.scheduling_priority is not None and op.opcode == 'linear'
                and len(p.covered_execution_indices) == 1 and p.command.provider_id == 1
                and p.command.tag == CommandTag.CUBLASLT_MATMUL):
            groups[op.site].append(index)

    def constant_expression(value_id):
        v = schedule.values[value_id]
        if v.storage == ValueStorage.CONSTANT: return ('constant', value_id, v.type)
        if v.producer is None: return None
        op = schedule.ops[v.producer]
        if op.opcode not in {'cast', 'reshape', 'transpose', 'broadcast_in_dim'} or len(op.inputs) != 1:
            return None
        source = constant_expression(op.inputs[0])
        return (op.opcode, op.attributes, v.type, source) if source is not None else None

    claimed, replacements, caps, used = set(), {}, {}, set()
    for indices in groups.values():
        indices.sort(key=lambda i: records[i].execution_index)
        cmds = [records[i].command for i in indices]
        if (any(len(c.operands) != 4 or tuple(o.access for o in c.operands) != (A.READ,A.READ,A.READ,A.WRITE)
                or any(o.byte_offset for o in c.operands) for c in cmds)
                or any(c.payload != cmds[0].payload for c in cmds[1:])):
            continue
        original = CublasLtLinearPayload.from_bytes(cmds[0].payload)
        matches = [p for p in selections if p.batch == len(indices)
            and (p.problem.dtype, p.problem.m, p.problem.n, p.problem.k) ==
                (original.problem.dtype, original.problem.m * len(indices), original.problem.n, original.problem.k)]
        if not matches: continue
        packed, = matches
        if (packed.linear.compute_mode != original.compute_mode
                or packed.linear.cublaslt_version != original.cublaslt_version):
            raise ValidationError('packed linear may not silently change computation/library mode')
        signatures = [tuple(constant_expression(c.operands[i].value_id) for i in (1,2)) for c in cmds]
        if None in signatures[0] or any(s != signatures[0] for s in signatures[1:]): continue
        operands = (tuple(c.operands[0] for c in cmds) + cmds[0].operands[1:3]
                    + tuple(c.operands[3] for c in cmds))
        ins = tuple(schedule.values[o.value_id].type for o in operands if o.access == A.READ)
        outs = tuple(schedule.values[o.value_id].type for o in operands if o.access == A.WRITE)
        payload = packed.to_bytes()
        cap = ProviderCapability(1,1,0,f'cublaslt={packed.linear.cublaslt_version}',
            'cublaslt.linear.direct_rows.v1' if packed.direct_io else 'cublaslt.linear.packed_rows.v1',
            hashlib.sha256(payload).hexdigest(),packed.problem.target_arch,
            LoweringKind.GEMM,'packed_linear',ins,outs,
            (('batch',packed.batch),('direct_io',True)) if packed.direct_io else (('batch',packed.batch),),False,packed.workspace_bytes)
        command = ProviderCommand(CommandTag.CUBLASLT_MATMUL,1,1,0,cap.digest,operands,payload,
            workspace_bytes=packed.workspace_bytes,capture_safe=False)
        covered = tuple(sorted(i for index in indices for i in records[index].covered_execution_indices))
        replacements[indices[0]] = CommandPlacement(covered[0],covered,command)
        claimed.update(indices);caps[cap.digest] = cap;used.add(packed)
    if set(selections) != used:
        raise ValidationError('packed-linear selection has unmatched or ineligible shared-call shapes')
    result = tuple(replacements[i] if i in replacements else p for i,p in enumerate(records)
                   if i not in claimed or i in replacements)
    return result, tuple(caps.values())
