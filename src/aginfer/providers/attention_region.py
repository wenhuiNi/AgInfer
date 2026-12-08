"""Structural matchers for the BF16 GQA attention regions (denoise and prefix).

Each fuses its mask construction and output transpose into one attention command;
the bound payload decides how the command executes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from ..errors import ValidationError
from ..lowering.capability import ProviderCapability, dump_provider_capabilities
from ..lowering.command import CommandOperand, CommandTag, OperandAccess, ProviderCommand
from ..lowering.inventory import (
    InventoryOp,
    LoweringInventory,
    LoweringKind,
    RequirementStatus,
    TensorSignature,
    dump_lowering_inventory,
)
from ..lowering.memory import MemoryPlan
from ..lowering.schedule import ExecutionSchedule, ScheduledOp, dump_execution_schedule
from ..schema import AOT_ARCHES, CudaArch
from .build_binding import BuildBinding


ATTENTION_PARTIAL_LOWERING_SCHEMA = "aginfer.attention-partial-lowering.v1"


def _sig(dtype: str, shape: tuple[int, ...]) -> TensorSignature:
    return TensorSignature(dtype, shape, "row_major", "cuda")


@dataclass(frozen=True, slots=True)
class DenoiseAttentionProblem:
    target_arch: CudaArch

    def __post_init__(self) -> None:
        if self.target_arch not in AOT_ARCHES:
            raise ValidationError("denoise attention exact variant requires a delivered AOT architecture")

    @classmethod
    def from_inventory(
        cls, item: InventoryOp, *, target_arch: CudaArch
    ) -> "DenoiseAttentionProblem":
        if (
            not isinstance(item, InventoryOp)
            or item.status != RequirementStatus.REQUIRED
            or item.lowering_kind != LoweringKind.ATTENTION
            or item.opcode != "scaled_dot_product_attention"
            or len(item.input_types) != 4
            or len(item.output_types) != 1
        ):
            raise ValidationError("denoise attention requires an attention inventory site")
        expected_inputs = (
            _sig("bf16", (1, 8, 50, 256)),
            _sig("bf16", (1, 1, 1018, 256)),
            _sig("bf16", (1, 1, 1018, 256)),
            _sig("bool", (1, 8, 50, 1018)),
        )
        expected_outputs = (_sig("bf16", (1, 8, 50, 256)),)
        expected_attributes = (
            ("kv_group_size", 8),
            ("mask_fill", "dtype_min"),
            ("scale", 0.0625),
        )
        if (
            item.input_types != expected_inputs
            or item.output_types != expected_outputs
            or item.attributes != expected_attributes
        ):
            raise ValidationError(
                "attention site is outside the BF16 GQA denoise envelope"
            )
        return cls(target_arch)


@dataclass(frozen=True, slots=True)
class PrefixAttentionProblem:
    target_arch: CudaArch

    def __post_init__(self) -> None:
        if self.target_arch not in AOT_ARCHES:
            raise ValidationError("prefix attention exact variant requires a delivered AOT architecture")

    @classmethod
    def from_inventory(
        cls, item: InventoryOp, *, target_arch: CudaArch
    ) -> "PrefixAttentionProblem":
        if (
            not isinstance(item, InventoryOp)
            or item.status != RequirementStatus.REQUIRED
            or item.lowering_kind != LoweringKind.ATTENTION
            or item.opcode != "scaled_dot_product_attention"
            or len(item.input_types) != 4
            or len(item.output_types) != 1
        ):
            raise ValidationError(
                "prefix attention requires an attention inventory site"
            )
        expected_inputs = (
            _sig("bf16", (1, 8, 968, 256)),
            _sig("bf16", (1, 1, 968, 256)),
            _sig("bf16", (1, 1, 968, 256)),
            _sig("bool", (1, 8, 968, 968)),
        )
        expected_outputs = (_sig("bf16", (1, 8, 968, 256)),)
        expected_attributes = (
            ("kv_group_size", 8),
            ("mask_fill", "dtype_min"),
            ("scale", 0.0625),
        )
        if (
            item.input_types != expected_inputs
            or item.output_types != expected_outputs
            or item.attributes != expected_attributes
        ):
            raise ValidationError(
                "attention site is outside the BF16 GQA prefix envelope"
            )
        return cls(target_arch)


@dataclass(frozen=True, slots=True)
class AttentionLoweredCommand:
    execution_index: int
    site: str
    fused_execution_indices: tuple[int, ...]
    command: ProviderCommand

    def to_dict(self) -> dict[str, object]:
        return {
            "execution_index": self.execution_index,
            "site": self.site,
            "fused_execution_indices": list(self.fused_execution_indices),
            "capability_digest": self.command.capability_digest,
            "operands": [
                {"value_id": item.value_id, "access": item.access.name.lower()}
                for item in self.command.operands
            ],
            "payload_sha256": hashlib.sha256(self.command.payload).hexdigest(),
            "capture_safe": self.command.capture_safe,
        }


@dataclass(frozen=True, slots=True)
class AttentionPartialLowering:
    inventory_sha256: str
    schedule_sha256: str
    memory_plan_sha256: str
    capabilities: tuple[ProviderCapability, ...]
    commands: tuple[AttentionLoweredCommand, ...]
    fused_execution_indices: tuple[int, ...]
    elided_execution_indices: tuple[int, ...]
    unhandled_execution_indices: tuple[int, ...]

    @property
    def complete(self) -> bool:
        return not self.unhandled_execution_indices

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": ATTENTION_PARTIAL_LOWERING_SCHEMA,
            "inventory_sha256": self.inventory_sha256,
            "schedule_sha256": self.schedule_sha256,
            "memory_plan_sha256": self.memory_plan_sha256,
            "complete": self.complete,
            "summary": {
                "capabilities": len(self.capabilities),
                "commands": len(self.commands),
                "fused_executions": len(self.fused_execution_indices),
                "elided_executions": len(self.elided_execution_indices),
                "unhandled_executions": len(self.unhandled_execution_indices),
                "workspace_bytes": 0,
            },
            "capability_registry_sha256": hashlib.sha256(
                dump_provider_capabilities(self.capabilities).encode()
            ).hexdigest(),
            "commands": [item.to_dict() for item in self.commands],
            "fused_execution_indices": list(self.fused_execution_indices),
            "elided_execution_indices": list(self.elided_execution_indices),
            "unhandled_execution_indices": list(self.unhandled_execution_indices),
        }


def _capabilities(
    inventory: LoweringInventory, binding: BuildBinding, problem_type: type, target_arch: CudaArch
) -> tuple[ProviderCapability, ...]:
    if binding.target_arch != target_arch:
        raise ValidationError("attention binding target differs from capability target")
    capabilities: dict[str, ProviderCapability] = {}
    for item in inventory.ops:
        if item.opcode != "scaled_dot_product_attention":
            continue
        try:
            problem_type.from_inventory(item, target_arch=target_arch)
        except ValidationError:
            continue
        capability = binding.capability_for(item)
        capabilities.setdefault(capability.digest, capability)
    if not capabilities:
        raise ValidationError("attention binding matched no inventory sites")
    return tuple(sorted(capabilities.values(), key=lambda item: item.digest))


def lower_denoise_attention_commands(
    schedule: ExecutionSchedule,
    inventory: LoweringInventory,
    memory_plan: MemoryPlan,
    binding: BuildBinding,
    *,
    target_arch: CudaArch,
) -> AttentionPartialLowering:
    inventory_sha256 = hashlib.sha256(
        dump_lowering_inventory(inventory).encode()
    ).hexdigest()
    schedule_sha256 = hashlib.sha256(dump_execution_schedule(schedule).encode()).hexdigest()
    if schedule.inventory_sha256 != inventory_sha256:
        raise ValidationError("denoise attention inventory does not match its schedule")
    if memory_plan.schedule_sha256 != schedule_sha256:
        raise ValidationError("denoise attention memory plan does not match its schedule")
    if {item.value_id for item in memory_plan.allocations} != set(range(len(schedule.values))):
        raise ValidationError("denoise attention memory plan has incomplete value coverage")

    capabilities = _capabilities(inventory, binding, DenoiseAttentionProblem, target_arch)
    inventory_by_site = {item.site_id: item for item in inventory.ops}
    ops_by_index = {item.execution_index: item for item in schedule.ops}
    consumers: dict[int, list[ScheduledOp]] = {}
    entry_output_ids = {value_id for _, value_id in schedule.entry_outputs}
    for op in schedule.ops:
        for value_id in op.inputs:
            consumers.setdefault(value_id, []).append(op)

    supported: dict[int, tuple[ScheduledOp, ProviderCapability]] = {}
    for op in schedule.ops:
        item = inventory_by_site.get(op.site)
        if item is None or item.opcode != "scaled_dot_product_attention":
            continue
        try:
            DenoiseAttentionProblem.from_inventory(item, target_arch=target_arch)
        except ValidationError:
            continue
        supported[op.execution_index] = (op, binding.capability_for(item))

    commands: list[AttentionLoweredCommand] = []
    fused: set[int] = set()
    broadcast_ops: dict[int, ScheduledOp] = {}
    for execution_index, (op, capability) in supported.items():
        if len(op.inputs) != 4 or len(op.outputs) != 1:
            raise ValidationError("denoise attention scheduled arity is invalid")
        mask_value = schedule.values[op.inputs[3]]
        if mask_value.producer is None:
            raise ValidationError("denoise attention mask has no broadcast producer")
        broadcast = ops_by_index[mask_value.producer]
        if (
            broadcast.opcode != "broadcast_in_dim"
            or len(broadcast.inputs) != 1
            or len(broadcast.outputs) != 1
            or broadcast.outputs[0] != op.inputs[3]
            or broadcast.attributes
            != (("broadcast_dimensions", (0, 2, 3)), ("shape", (1, 8, 50, 1018)))
            or schedule.values[broadcast.inputs[0]].type
            != _sig("bool", (1, 50, 1018))
        ):
            raise ValidationError("denoise attention requires the exact head-broadcast mask")
        broadcast_ops[broadcast.execution_index] = broadcast
        if broadcast.outputs[0] in entry_output_ids or op.outputs[0] in entry_output_ids:
            raise ValidationError("denoise attention fused intermediates must not be public outputs")

        output_consumers = consumers.get(op.outputs[0], [])
        if len(output_consumers) != 1:
            raise ValidationError("denoise attention output must have one transpose consumer")
        transpose = output_consumers[0]
        if (
            transpose.opcode != "transpose"
            or transpose.invocation_id != op.invocation_id
            or transpose.attributes != (("permutation", (0, 2, 1, 3)),)
            or len(transpose.outputs) != 1
            or schedule.values[transpose.outputs[0]].type
            != _sig("bf16", (1, 50, 8, 256))
        ):
            raise ValidationError("denoise attention requires the exact BHSd-to-BSHd transpose")

        payload = binding.payload().to_bytes()
        fused_indices = (execution_index, transpose.execution_index)
        commands.append(
            AttentionLoweredCommand(
                execution_index,
                op.site,
                fused_indices,
                ProviderCommand(
                    tag=CommandTag.ATTENTION,
                    provider_id=capability.provider_id,
                    abi_major=capability.abi_major,
                    abi_minor=capability.abi_minor,
                    capability_digest=capability.digest,
                    operands=(
                        CommandOperand(op.inputs[0], OperandAccess.READ),
                        CommandOperand(op.inputs[1], OperandAccess.READ),
                        CommandOperand(op.inputs[2], OperandAccess.READ),
                        CommandOperand(broadcast.inputs[0], OperandAccess.READ),
                        CommandOperand(transpose.outputs[0], OperandAccess.WRITE),
                    ),
                    payload=payload,
                    workspace_bytes=capability.workspace_bytes,
                    capture_safe=capability.supports_capture,
                ),
            )
        )
        fused.update(fused_indices)

    for broadcast in broadcast_ops.values():
        if any(consumer.execution_index not in supported for consumer in consumers[broadcast.outputs[0]]):
            raise ValidationError("denoise attention mask broadcast has an unsupported consumer")
        fused.add(broadcast.execution_index)

    elided = set(memory_plan.elided_ops)
    unhandled = tuple(
        op.execution_index
        for op in schedule.ops
        if op.execution_index not in fused and op.execution_index not in elided
    )
    memory_plan_sha256 = hashlib.sha256(
        (_canonical_json(memory_plan.to_dict()) + "\n").encode()
    ).hexdigest()
    return AttentionPartialLowering(
        inventory_sha256,
        schedule_sha256,
        memory_plan_sha256,
        capabilities,
        tuple(commands),
        tuple(sorted(fused)),
        tuple(sorted(elided)),
        unhandled,
    )


def lower_prefix_attention_commands(
    schedule: ExecutionSchedule,
    inventory: LoweringInventory,
    memory_plan: MemoryPlan,
    binding: BuildBinding,
    *,
    target_arch: CudaArch,
) -> AttentionPartialLowering:
    inventory_sha256 = hashlib.sha256(
        dump_lowering_inventory(inventory).encode()
    ).hexdigest()
    schedule_sha256 = hashlib.sha256(dump_execution_schedule(schedule).encode()).hexdigest()
    if schedule.inventory_sha256 != inventory_sha256:
        raise ValidationError(
            "prefix attention inventory does not match its schedule"
        )
    if memory_plan.schedule_sha256 != schedule_sha256:
        raise ValidationError(
            "prefix attention memory plan does not match its schedule"
        )
    if {item.value_id for item in memory_plan.allocations} != set(
        range(len(schedule.values))
    ):
        raise ValidationError(
            "prefix attention memory plan has incomplete value coverage"
        )

    capabilities = _capabilities(inventory, binding, PrefixAttentionProblem, target_arch)
    inventory_by_site = {item.site_id: item for item in inventory.ops}
    ops_by_index = {item.execution_index: item for item in schedule.ops}
    consumers: dict[int, list[ScheduledOp]] = {}
    entry_output_ids = {value_id for _, value_id in schedule.entry_outputs}
    for op in schedule.ops:
        for value_id in op.inputs:
            consumers.setdefault(value_id, []).append(op)

    supported: dict[int, tuple[ScheduledOp, ProviderCapability]] = {}
    for op in schedule.ops:
        item = inventory_by_site.get(op.site)
        if item is None or item.opcode != "scaled_dot_product_attention":
            continue
        try:
            PrefixAttentionProblem.from_inventory(
                item, target_arch=target_arch
            )
        except ValidationError:
            continue
        supported[op.execution_index] = (op, binding.capability_for(item))

    commands: list[AttentionLoweredCommand] = []
    fused: set[int] = set()
    mask_chains: dict[
        int, tuple[ScheduledOp, ScheduledOp, ScheduledOp, ScheduledOp, int]
    ] = {}
    for execution_index, (op, capability) in supported.items():
        if len(op.inputs) != 4 or len(op.outputs) != 1:
            raise ValidationError("prefix attention scheduled arity is invalid")

        head_mask_value = schedule.values[op.inputs[3]]
        if head_mask_value.producer is None:
            raise ValidationError(
                "prefix attention mask has no head-broadcast producer"
            )
        head_broadcast = ops_by_index[head_mask_value.producer]
        if (
            head_broadcast.opcode != "broadcast_in_dim"
            or len(head_broadcast.inputs) != 1
            or len(head_broadcast.outputs) != 1
            or head_broadcast.outputs[0] != op.inputs[3]
            or head_broadcast.attributes
            != (
                ("broadcast_dimensions", (0, 2, 3)),
                ("shape", (1, 8, 968, 968)),
            )
            or schedule.values[head_broadcast.inputs[0]].type
            != _sig("bool", (1, 968, 968))
        ):
            raise ValidationError(
                "prefix attention requires the exact head-broadcast mask"
            )

        mask_2d_value = schedule.values[head_broadcast.inputs[0]]
        if mask_2d_value.producer is None:
            raise ValidationError(
                "prefix attention 2-D mask has no logical-and producer"
            )
        logical_and = ops_by_index[mask_2d_value.producer]
        if (
            logical_and.opcode != "logical_and"
            or logical_and.attributes
            or len(logical_and.inputs) != 2
            or len(logical_and.outputs) != 1
            or logical_and.outputs[0] != head_broadcast.inputs[0]
        ):
            raise ValidationError(
                "prefix attention requires the exact key/query logical-and"
            )

        broadcasts = []
        for value_id in logical_and.inputs:
            value = schedule.values[value_id]
            if value.producer is None:
                raise ValidationError(
                    "prefix attention key/query mask has no producer"
                )
            broadcasts.append(ops_by_index[value.producer])
        by_dimensions = {dict(item.attributes).get("broadcast_dimensions"): item for item in broadcasts}
        key_broadcast = by_dimensions.get((0, 2))
        query_broadcast = by_dimensions.get((0, 1))
        if key_broadcast is None or query_broadcast is None:
            raise ValidationError(
                "prefix attention requires distinct key/query broadcasts"
            )
        for mask_broadcast, dimensions in (
            (key_broadcast, (0, 2)),
            (query_broadcast, (0, 1)),
        ):
            if (
                mask_broadcast.opcode != "broadcast_in_dim"
                or len(mask_broadcast.inputs) != 1
                or len(mask_broadcast.outputs) != 1
                or mask_broadcast.attributes
                != (
                    ("broadcast_dimensions", dimensions),
                    ("shape", (1, 968, 968)),
                )
                or schedule.values[mask_broadcast.inputs[0]].type
                != _sig("bool", (1, 968))
            ):
                raise ValidationError(
                    "prefix attention requires exact pad-mask broadcasts"
                )
        pad_mask_value_id = key_broadcast.inputs[0]
        if query_broadcast.inputs[0] != pad_mask_value_id:
            raise ValidationError(
                "prefix key/query broadcasts must share one pad mask"
            )
        if (
            consumers.get(key_broadcast.outputs[0], []) != [logical_and]
            or consumers.get(query_broadcast.outputs[0], []) != [logical_and]
            or consumers.get(logical_and.outputs[0], []) != [head_broadcast]
        ):
            raise ValidationError(
                "prefix mask intermediates must have exclusive consumers"
            )
        if any(
            value_id in entry_output_ids
            for value_id in (
                key_broadcast.outputs[0],
                query_broadcast.outputs[0],
                logical_and.outputs[0],
                head_broadcast.outputs[0],
                op.outputs[0],
            )
        ):
            raise ValidationError(
                "prefix fused intermediates must not be public outputs"
            )
        mask_chains[head_broadcast.execution_index] = (
            key_broadcast,
            query_broadcast,
            logical_and,
            head_broadcast,
            pad_mask_value_id,
        )

        output_consumers = consumers.get(op.outputs[0], [])
        if len(output_consumers) != 1:
            raise ValidationError(
                "prefix attention output must have one transpose consumer"
            )
        transpose = output_consumers[0]
        if (
            transpose.opcode != "transpose"
            or transpose.invocation_id != op.invocation_id
            or transpose.attributes != (("permutation", (0, 2, 1, 3)),)
            or len(transpose.outputs) != 1
            or schedule.values[transpose.outputs[0]].type
            != _sig("bf16", (1, 968, 8, 256))
        ):
            raise ValidationError(
                "prefix attention requires the exact BHSd-to-BSHd transpose"
            )

        payload = binding.payload().to_bytes()
        fused_indices = (execution_index, transpose.execution_index)
        commands.append(
            AttentionLoweredCommand(
                execution_index,
                op.site,
                fused_indices,
                ProviderCommand(
                    tag=CommandTag.ATTENTION,
                    provider_id=capability.provider_id,
                    abi_major=capability.abi_major,
                    abi_minor=capability.abi_minor,
                    capability_digest=capability.digest,
                    operands=(
                        CommandOperand(op.inputs[0], OperandAccess.READ),
                        CommandOperand(op.inputs[1], OperandAccess.READ),
                        CommandOperand(op.inputs[2], OperandAccess.READ),
                        CommandOperand(pad_mask_value_id, OperandAccess.READ),
                        CommandOperand(transpose.outputs[0], OperandAccess.WRITE),
                    ),
                    payload=payload,
                    workspace_bytes=capability.workspace_bytes,
                    capture_safe=capability.supports_capture,
                ),
            )
        )
        fused.update(fused_indices)

    for key_broadcast, query_broadcast, logical_and, head_broadcast, _ in mask_chains.values():
        if any(
            consumer.execution_index not in supported
            for consumer in consumers.get(head_broadcast.outputs[0], [])
        ):
            raise ValidationError(
                "prefix head mask has an unsupported consumer"
            )
        fused.update(
            (
                key_broadcast.execution_index,
                query_broadcast.execution_index,
                logical_and.execution_index,
                head_broadcast.execution_index,
            )
        )

    elided = set(memory_plan.elided_ops)
    unhandled = tuple(
        op.execution_index
        for op in schedule.ops
        if op.execution_index not in fused and op.execution_index not in elided
    )
    memory_plan_sha256 = hashlib.sha256(
        (_canonical_json(memory_plan.to_dict()) + "\n").encode()
    ).hexdigest()
    return AttentionPartialLowering(
        inventory_sha256,
        schedule_sha256,
        memory_plan_sha256,
        capabilities,
        tuple(commands),
        tuple(sorted(fused)),
        tuple(sorted(elided)),
        unhandled,
    )


def dump_attention_partial_lowering(
    lowering: AttentionPartialLowering,
) -> str:
    return _canonical_json(lowering.to_dict()) + "\n"


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
