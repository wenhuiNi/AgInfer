from __future__ import annotations

from .build_binding import BuildBinding, is_build_binding

import hashlib
import json
from dataclasses import dataclass

from ..errors import ValidationError
from ..lowering.capability import ProviderCapability, dump_provider_capabilities
from ..lowering.command import CommandOperand, CommandTag, OperandAccess, ProviderCommand
from ..lowering.inventory import LoweringInventory, dump_lowering_inventory
from ..lowering.memory import MemoryPlan
from ..lowering.schedule import ExecutionSchedule, dump_execution_schedule
from ..schema import CudaArch
from .aot_cuda import AotActivationProblem


AOT_ACTIVATION_PARTIAL_LOWERING_SCHEMA = (
    "aginfer.aot-activation-partial-lowering.v1"
)


@dataclass(frozen=True, slots=True)
class AotActivationLoweredCommand:
    execution_index: int
    site: str
    command: ProviderCommand

    def to_dict(self) -> dict[str, object]:
        return {
            "execution_index": self.execution_index,
            "site": self.site,
            "capability_digest": self.command.capability_digest,
            "operands": [
                {"value_id": item.value_id, "access": item.access.name.lower()}
                for item in self.command.operands
            ],
            "payload_sha256": hashlib.sha256(self.command.payload).hexdigest(),
            "capture_safe": self.command.capture_safe,
        }


@dataclass(frozen=True, slots=True)
class AotActivationPartialLowering:
    inventory_sha256: str
    schedule_sha256: str
    memory_plan_sha256: str
    capabilities: tuple[ProviderCapability, ...]
    commands: tuple[AotActivationLoweredCommand, ...]
    elided_execution_indices: tuple[int, ...]
    unhandled_execution_indices: tuple[int, ...]

    @property
    def complete(self) -> bool:
        return not self.unhandled_execution_indices

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": AOT_ACTIVATION_PARTIAL_LOWERING_SCHEMA,
            "inventory_sha256": self.inventory_sha256,
            "schedule_sha256": self.schedule_sha256,
            "memory_plan_sha256": self.memory_plan_sha256,
            "complete": self.complete,
            "summary": {
                "capabilities": len(self.capabilities),
                "commands": len(self.commands),
                "elided_executions": len(self.elided_execution_indices),
                "unhandled_executions": len(self.unhandled_execution_indices),
                "workspace_bytes": 0,
            },
            "capability_registry_sha256": hashlib.sha256(
                dump_provider_capabilities(self.capabilities).encode()
            ).hexdigest(),
            "commands": [item.to_dict() for item in self.commands],
            "elided_execution_indices": list(self.elided_execution_indices),
            "unhandled_execution_indices": list(self.unhandled_execution_indices),
        }


def _binding_map(
    bindings: tuple[BuildBinding, ...], *, target_arch: CudaArch
) -> dict[AotActivationProblem, BuildBinding]:
    if not isinstance(bindings, tuple) or not bindings:
        raise ValidationError("AOT activation bindings must be a non-empty tuple")
    result: dict[AotActivationProblem, BuildBinding] = {}
    for binding in bindings:
        if not is_build_binding(binding, AotActivationProblem):
            raise ValidationError("AOT activation binding is invalid")
        if binding.problem.target_arch != target_arch:
            raise ValidationError("AOT activation binding target differs from capability target")
        if binding.problem in result:
            raise ValidationError("AOT activation bindings contain a duplicate problem")
        result[binding.problem] = binding
    return result


def make_aot_activation_capabilities(
    inventory: LoweringInventory,
    bindings: tuple[BuildBinding, ...],
    *,
    target_arch: CudaArch,
) -> tuple[ProviderCapability, ...]:
    if not isinstance(inventory, LoweringInventory):
        raise ValidationError("AOT activation capabilities require a LoweringInventory")
    by_problem = _binding_map(bindings, target_arch=target_arch)
    capabilities: dict[str, ProviderCapability] = {}
    matched: set[AotActivationProblem] = set()
    for item in inventory.ops:
        if item.opcode not in {"gelu", "silu"}:
            continue
        try:
            problem = AotActivationProblem.from_inventory(
                item, target_arch=target_arch
            )
        except ValidationError:
            continue
        binding = by_problem.get(problem)
        if binding is None:
            continue
        capability = binding.capability_for(item)
        capabilities.setdefault(capability.digest, capability)
        matched.add(problem)
    if set(by_problem) - matched:
        raise ValidationError(
            "AOT activation binding matched no inventory site for one problem"
        )
    return tuple(sorted(capabilities.values(), key=lambda item: item.digest))


def lower_aot_activation_commands(
    schedule: ExecutionSchedule,
    inventory: LoweringInventory,
    memory_plan: MemoryPlan,
    bindings: tuple[BuildBinding, ...],
    *,
    target_arch: CudaArch,
) -> AotActivationPartialLowering:
    if not isinstance(schedule, ExecutionSchedule):
        raise ValidationError("AOT activation lowering requires an ExecutionSchedule")
    if not isinstance(memory_plan, MemoryPlan):
        raise ValidationError("AOT activation lowering requires a MemoryPlan")
    inventory_sha256 = hashlib.sha256(
        dump_lowering_inventory(inventory).encode()
    ).hexdigest()
    schedule_sha256 = hashlib.sha256(
        dump_execution_schedule(schedule).encode()
    ).hexdigest()
    if schedule.inventory_sha256 != inventory_sha256:
        raise ValidationError("AOT activation inventory does not match its schedule")
    if memory_plan.schedule_sha256 != schedule_sha256:
        raise ValidationError("AOT activation memory plan does not match its schedule")
    if {item.value_id for item in memory_plan.allocations} != set(
        range(len(schedule.values))
    ):
        raise ValidationError("AOT activation memory plan has incomplete value coverage")

    by_problem = _binding_map(bindings, target_arch=target_arch)
    capabilities = make_aot_activation_capabilities(
        inventory, bindings, target_arch=target_arch
    )
    inventory_by_site = {item.site_id: item for item in inventory.ops}
    commands: list[AotActivationLoweredCommand] = []
    handled: set[int] = set()
    for op in schedule.ops:
        item = inventory_by_site.get(op.site)
        if item is None or item.opcode not in {"gelu", "silu"}:
            continue
        try:
            problem = AotActivationProblem.from_inventory(
                item, target_arch=target_arch
            )
        except ValidationError:
            continue
        binding = by_problem.get(problem)
        if binding is None:
            continue
        if len(op.inputs) != 1 or len(op.outputs) != 1:
            raise ValidationError("AOT activation scheduled arity is invalid")
        actual_inputs = tuple(schedule.values[index].type for index in op.inputs)
        actual_outputs = tuple(schedule.values[index].type for index in op.outputs)
        if actual_inputs != item.input_types or actual_outputs != item.output_types:
            raise ValidationError(
                "AOT activation scheduled operand types differ from inventory"
            )
        capability = binding.capability_for(item)
        commands.append(
            AotActivationLoweredCommand(
                op.execution_index,
                op.site,
                ProviderCommand(
                    tag=CommandTag.CUDA_KERNEL,
                    provider_id=capability.provider_id,
                    abi_major=capability.abi_major,
                    abi_minor=capability.abi_minor,
                    capability_digest=capability.digest,
                    operands=(
                        CommandOperand(op.inputs[0], OperandAccess.READ),
                        CommandOperand(op.outputs[0], OperandAccess.WRITE),
                    ),
                    payload=binding.payload().to_bytes(),
                    capture_safe=capability.supports_capture,
                ),
            )
        )
        handled.add(op.execution_index)

    elided = set(memory_plan.elided_ops)
    if handled & elided:
        raise ValidationError("AOT activation command overlaps a memory-elided op")
    unhandled = tuple(
        op.execution_index
        for op in schedule.ops
        if op.execution_index not in handled and op.execution_index not in elided
    )
    memory_plan_sha256 = hashlib.sha256(
        (_canonical_json(memory_plan.to_dict()) + "\n").encode()
    ).hexdigest()
    return AotActivationPartialLowering(
        inventory_sha256,
        schedule_sha256,
        memory_plan_sha256,
        capabilities,
        tuple(commands),
        tuple(sorted(elided)),
        unhandled,
    )


def dump_aot_activation_partial_lowering(
    lowering: AotActivationPartialLowering,
) -> str:
    if not isinstance(lowering, AotActivationPartialLowering):
        raise ValidationError(
            "AOT activation dump requires an AotActivationPartialLowering"
        )
    return _canonical_json(lowering.to_dict()) + "\n"


def _positive(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValidationError(f"AOT activation {label} must be positive")


def _digest(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in "0123456789abcdef" for char in value)
        or not any(char != "0" for char in value)
    ):
        raise ValidationError(f"AOT activation {label} must be a SHA-256 digest")


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
