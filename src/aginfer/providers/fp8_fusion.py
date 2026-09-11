"""Compose verified packed GELU/mul and block128 quantizer boundaries."""
from dataclasses import replace
import hashlib

from .fp8 import Fp8Payload
from .gelu_mul import FusedCommand, GeluMulPayload
from ..lowering.capability import ProviderCapability
from ..lowering.command import CommandOperand, OperandAccess
from ..lowering.inventory import LoweringKind
from ..schema import CudaArch


def fuse_fp8_gelu_mul(schedule, lowered):
    """Reuse the packed FFN matcher; refuse shared/exported intermediate views.

    Called only after explicit model quantization and packed GELU lowering.
    Keeps BF16 GELU/product rounding and dynamic scale semantics unchanged.
    The fused provider consumes the original packed row-major BF16 buffer;
    singleton/reshape views need no physical copies or runtime repacking.
    """
    if 'gelu_mul' not in lowered or 'fp8' not in lowered:
        return
    consumers = {}
    producers = {v: op for op in schedule.ops for v in op.outputs}
    for op in schedule.ops:
        for v in op.inputs:
            consumers.setdefault(v, []).append(op)
    exported = {v for _, v in schedule.entry_outputs}
    candidates = {c.command.operands[-1].value_id: c for c in lowered['gelu_mul'].commands}
    commands, caps, removed = [], list(lowered['fp8'].capabilities), set()
    for quant in lowered['fp8'].commands:
        payload = Fp8Payload.from_bytes(quant.command.payload)
        if payload.kind != 2:
            commands.append(quant); continue
        source = quant.command.operands[0].value_id
        valid = True
        while True:
            if source in exported or len(consumers.get(source, ())) != 1:
                valid = False; break
            op = producers.get(source)
            if op is None or op.opcode != 'reshape':
                break
            source = op.inputs[0]
        gelu = candidates.get(source)
        if not valid or gelu is None:
            commands.append(quant); continue
        form = GeluMulPayload.from_bytes(gelu.command.payload).problem
        if (not form.packed_width or form.packed_width != payload.k
                or form.numel != payload.m * payload.k or gelu.execution_index in removed):
            commands.append(quant); continue
        packed = gelu.command.operands[0].value_id
        data = Fp8Payload(3, payload.m, 0, payload.k).to_bytes()
        outputs = tuple(schedule.values[o.value_id].type for o in quant.command.operands[1:])
        cap = ProviderCapability(6, 1, 0, 'aginfer-fp8-block128=1',
            'aginfer.fp8.packed_gelu_mul.block128.v1', hashlib.sha256(data).hexdigest(),
            CudaArch.SM120, LoweringKind.AOT_CUDA, 'gelu_mul_fp8',
            (schedule.values[packed].type,), outputs,
            (('intermediate_round', 'bf16'), ('producer', 'gelu_mul')), True, 0)
        command = replace(quant.command, payload=data, capability_digest=cap.digest,
            operands=(CommandOperand(packed, OperandAccess.READ), *quant.command.operands[1:]))
        # Reshape views belong to memory-plan elision, not command coverage.
        covered = tuple(sorted((*gelu.fused_execution_indices, quant.execution_index)))
        commands.append(FusedCommand(covered[0], covered, command))
        caps.append(cap); removed.add(gelu.execution_index)
    used = {c.command.capability_digest for c in commands}
    lowered['fp8'] = replace(lowered['fp8'], commands=tuple(commands),
        capabilities=tuple(c for c in caps if c.digest in used))
    lowered['gelu_mul'] = replace(lowered['gelu_mul'], commands=tuple(
        c for c in lowered['gelu_mul'].commands if c.execution_index not in removed))
    if not lowered['gelu_mul'].commands:
        del lowered['gelu_mul']
