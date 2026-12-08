from __future__ import annotations

from .build_binding import BuildBinding, is_build_binding

import hashlib
import json
import struct
from dataclasses import dataclass

from ..errors import FormatError, ValidationError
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
from ..lowering.schedule import ExecutionSchedule, dump_execution_schedule
from ..schema import AOT_ARCHES, CudaArch


TIME_EMBEDDING_PAYLOAD_MAGIC = b"AITEM1\0\0"
TIME_EMBEDDING_PAYLOAD = struct.Struct("<8sHH" + "I" * 20 + "Q" * 6 + "32s20s")
TIME_EMBEDDING_PARTIAL_LOWERING_SCHEMA = "aginfer.time-embedding-partial-lowering.v1"

assert TIME_EMBEDDING_PAYLOAD.size == 192


def _sig(shape: tuple[int, ...]) -> TensorSignature:
    return TensorSignature("f32", shape, "row_major", "cuda")


@dataclass(frozen=True, slots=True)
class TimeEmbeddingProblem:
    target_arch: CudaArch

    def __post_init__(self) -> None:
        if self.target_arch not in AOT_ARCHES:
            raise ValidationError("time embedding exact variant requires a delivered AOT architecture")

    @classmethod
    def from_inventory(
        cls, item: InventoryOp, *, target_arch: CudaArch
    ) -> "TimeEmbeddingProblem":
        if (
            not isinstance(item, InventoryOp)
            or item.status != RequirementStatus.REQUIRED
            or item.lowering_kind != LoweringKind.AOT_CUDA
            or item.opcode != "sinusoidal_embedding"
            or item.input_types != (_sig((1,)),)
            or item.output_types != (_sig((1, 1024)),)
            or item.attributes
            != (("dimension", 1024), ("max_period", 4.0), ("min_period", 0.004))
        ):
            raise ValidationError(
                "time embedding operation is outside the delivered exact envelope"
            )
        return cls(target_arch)


@dataclass(frozen=True, slots=True)
class TimeEmbeddingPayload:
    problem: TimeEmbeddingProblem
    module_bytes: int
    module_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.problem, TimeEmbeddingProblem):
            raise ValidationError("time embedding payload problem is invalid")
        _positive(self.module_bytes, "module bytes")
        _digest(self.module_sha256, "module SHA-256")

    def to_bytes(self) -> bytes:
        return TIME_EMBEDDING_PAYLOAD.pack(
            TIME_EMBEDDING_PAYLOAD_MAGIC,
            1,
            0,
            int(self.problem.target_arch),
            1,
            1,
            1,
            1024,
            512,
            2,
            256,
            4,
            4,
            1,
            1,
            2,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            4,
            4096,
            self.module_bytes,
            struct.unpack("<Q", struct.pack("<d", 0.004))[0],
            struct.unpack("<Q", struct.pack("<d", 4.0))[0],
            0,
            bytes.fromhex(self.module_sha256),
            bytes(20),
        )

    @classmethod
    def from_bytes(cls, data: bytes | memoryview) -> "TimeEmbeddingPayload":
        view = memoryview(data)
        if len(view) != TIME_EMBEDDING_PAYLOAD.size:
            raise FormatError("time embedding payload must have its exact fixed size")
        fields = TIME_EMBEDDING_PAYLOAD.unpack(view)
        if fields[0] != TIME_EMBEDDING_PAYLOAD_MAGIC or fields[1:3] != (1, 0):
            raise FormatError("time embedding payload header is invalid")
        try:
            parsed = cls(
                TimeEmbeddingProblem(CudaArch(fields[3])), fields[25], fields[29].hex()
            )
        except (ValueError, ValidationError) as exc:
            raise FormatError(str(exc)) from exc
        if bytes(view) != parsed.to_bytes():
            raise FormatError(
                "time embedding payload is outside the delivered exact variant"
            )
        return parsed


@dataclass(frozen=True, slots=True)
class TimeEmbeddingLoweredCommand:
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
class TimeEmbeddingPartialLowering:
    inventory_sha256: str
    schedule_sha256: str
    memory_plan_sha256: str
    capabilities: tuple[ProviderCapability, ...]
    commands: tuple[TimeEmbeddingLoweredCommand, ...]
    elided_execution_indices: tuple[int, ...]
    unhandled_execution_indices: tuple[int, ...]

    @property
    def complete(self) -> bool:
        return not self.unhandled_execution_indices

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": TIME_EMBEDDING_PARTIAL_LOWERING_SCHEMA,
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


def make_time_embedding_capabilities(
    inventory: LoweringInventory,
    binding: BuildBinding,
    *,
    target_arch: CudaArch,
) -> tuple[ProviderCapability, ...]:
    if not isinstance(inventory, LoweringInventory):
        raise ValidationError("time embedding capabilities require an inventory")
    if not is_build_binding(binding, TimeEmbeddingProblem):
        raise ValidationError("time embedding binding is invalid")
    if binding.problem.target_arch != target_arch:
        raise ValidationError("time embedding binding target differs from capability target")
    result: dict[str, ProviderCapability] = {}
    for item in inventory.ops:
        try:
            TimeEmbeddingProblem.from_inventory(item, target_arch=target_arch)
        except ValidationError:
            continue
        capability = binding.capability_for(item)
        result.setdefault(capability.digest, capability)
    if not result:
        raise ValidationError("time embedding binding matched no inventory site")
    return tuple(sorted(result.values(), key=lambda item: item.digest))


def lower_time_embedding_commands(
    schedule: ExecutionSchedule,
    inventory: LoweringInventory,
    memory_plan: MemoryPlan,
    binding: BuildBinding,
    *,
    target_arch: CudaArch,
) -> TimeEmbeddingPartialLowering:
    if not isinstance(schedule, ExecutionSchedule) or not isinstance(memory_plan, MemoryPlan):
        raise ValidationError("time embedding lowering needs a schedule and memory plan")
    inventory_sha = hashlib.sha256(dump_lowering_inventory(inventory).encode()).hexdigest()
    schedule_sha = hashlib.sha256(dump_execution_schedule(schedule).encode()).hexdigest()
    if schedule.inventory_sha256 != inventory_sha or memory_plan.schedule_sha256 != schedule_sha:
        raise ValidationError("time embedding stage identities do not match")
    if {item.value_id for item in memory_plan.allocations} != set(range(len(schedule.values))):
        raise ValidationError("time embedding memory plan has incomplete value coverage")
    capabilities = make_time_embedding_capabilities(
        inventory, binding, target_arch=target_arch
    )
    by_site = {item.site_id: item for item in inventory.ops}
    commands: list[TimeEmbeddingLoweredCommand] = []
    handled: set[int] = set()
    for op in schedule.ops:
        item = by_site.get(op.site)
        if item is None:
            continue
        try:
            TimeEmbeddingProblem.from_inventory(item, target_arch=target_arch)
        except ValidationError:
            continue
        if len(op.inputs) != 1 or len(op.outputs) != 1:
            raise ValidationError("time embedding scheduled arity is invalid")
        if (
            tuple(schedule.values[index].type for index in op.inputs) != item.input_types
            or tuple(schedule.values[index].type for index in op.outputs) != item.output_types
        ):
            raise ValidationError("time embedding scheduled types differ from inventory")
        capability = binding.capability_for(item)
        commands.append(
            TimeEmbeddingLoweredCommand(
                op.execution_index,
                op.site,
                ProviderCommand(
                    CommandTag.CUDA_KERNEL,
                    capability.provider_id,
                    capability.abi_major,
                    capability.abi_minor,
                    capability.digest,
                    (
                        CommandOperand(op.inputs[0], OperandAccess.READ),
                        CommandOperand(op.outputs[0], OperandAccess.WRITE),
                    ),
                    binding.payload().to_bytes(),
                    capture_safe=capability.supports_capture,
                ),
            )
        )
        handled.add(op.execution_index)
    elided = set(memory_plan.elided_ops)
    if handled & elided:
        raise ValidationError("time embedding overlaps a memory-elided op")
    unhandled = tuple(
        op.execution_index
        for op in schedule.ops
        if op.execution_index not in handled and op.execution_index not in elided
    )
    memory_sha = hashlib.sha256((_canonical(memory_plan.to_dict()) + "\n").encode()).hexdigest()
    return TimeEmbeddingPartialLowering(
        inventory_sha,
        schedule_sha,
        memory_sha,
        capabilities,
        tuple(commands),
        tuple(sorted(elided)),
        unhandled,
    )


def dump_time_embedding_partial_lowering(lowering: TimeEmbeddingPartialLowering) -> str:
    if not isinstance(lowering, TimeEmbeddingPartialLowering):
        raise ValidationError("time embedding dump requires its partial lowering")
    return _canonical(lowering.to_dict()) + "\n"


def _positive(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValidationError(f"time embedding {label} must be positive")


def _digest(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        or not any(character != "0" for character in value)
    ):
        raise ValidationError(f"time embedding {label} must be a SHA-256 digest")


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
