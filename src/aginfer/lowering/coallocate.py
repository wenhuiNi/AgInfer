"""Conservative contiguous allocation for explicit direct-row GEMM operands."""
from ..errors import ValidationError
from ..providers.packed_linear import PackedLinearPayload


def direct_row_groups(records, roots, allocations):
    from .memory import AllocationRegion
    from .command import CommandTag, OperandAccess as A
    groups = []
    for placement in records:
        c = placement.command
        if c.provider_id != 1 or not c.payload.startswith(b'AIBLM1\0\0'):
            continue
        p = PackedLinearPayload.from_bytes(c.payload)
        if not p.direct_io:
            continue
        if (c.tag != CommandTag.CUBLASLT_MATMUL or len(c.operands) != 2*p.batch+2
                or tuple(o.access for o in c.operands) != (A.READ,)*(p.batch+2)+(A.WRITE,)*p.batch):
            raise ValidationError('direct rows require the exact linear operand contract')
        for operands, size in ((c.operands[:p.batch], p.input_bytes),
                               (c.operands[p.batch+2:], p.output_bytes)):
            group = []
            for o in operands:
                a = allocations[roots[o.value_id]]
                if (o.byte_offset or a.region != AllocationRegion.ARENA
                        or a.byte_size != size or allocations[o.value_id].byte_size != size):
                    raise ValidationError('direct rows require whole, equally-sized temporary slices')
                group.append(a.value_id)
            groups.append(tuple(group))
    return tuple(groups)


def allocate_coalesced(pending, groups, alignment):
    from .memory import _allocate_intervals, _checked_add
    by_id = {item[1]: item for item in pending}
    claimed, bundles = set(), {}
    for group in groups:
        if len(set(group)) != len(group) or claimed.intersection(group):
            raise ValidationError('direct row groups may not repeat or share storage roots')
        if any(v not in by_id for v in group):
            raise ValidationError('direct rows cannot coallocate external, dead or terminal values')
        items = [by_id[v] for v in group]
        total = 0
        for item in items:
            _checked_add(total, item[3], 'direct row bundle')
            total += item[3]
        bundles[group[0]] = (tuple(items), min(i[0] for i in items), max(i[2] for i in items), total)
        claimed.update(group)
    combined = [i for i in pending if i[1] not in claimed]
    combined += [(start, v, end, size) for v, (_, start, end, size) in bundles.items()]
    placed, extent, peak = _allocate_intervals(combined, alignment)
    expanded = []
    for start, v, end, size, offset in placed:
        if v not in bundles:
            expanded.append((start, v, end, size, offset))
            continue
        # Reserve every slice for the union lifetime. The ordinary allocator
        # cannot lend a not-yet-written or already-consumed slice to another op.
        for _, member, _, member_size in bundles[v][0]:
            expanded.append((start, member, end, member_size, offset))
            offset += member_size
    return sorted(expanded), extent, peak
