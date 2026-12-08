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
from ..lowering.schedule import ExecutionSchedule, ScheduledOp, dump_execution_schedule
from ..schema import AOT_ARCHES, CudaArch
from .cublaslt import CublasLtDType, CublasLtLinearPayload, CublasLtLinearProblem


PATCH_PROJECTION_HEADER_MAGIC = b"AIPPA1\0\0"
PATCH_PROJECTION_HEADER = struct.Struct("<8sHH24I6Q32s4s")
PATCH_PROJECTION_PAYLOAD_SIZE = 384
PATCH_PROJECTION_PARTIAL_LOWERING_SCHEMA = "aginfer.patch-projection-partial-lowering.v1"
PATCH_MATRIX_BYTES = 256 * 588 * 4

assert PATCH_PROJECTION_HEADER.size == 192


def _sig(shape: tuple[int, ...]) -> TensorSignature:
    return TensorSignature("f32", shape, "row_major", "cuda")


_IMAGE = _sig((1, 3, 224, 224))
_WEIGHT = _sig((1152, 3, 14, 14))
_BIAS = _sig((1152,))
_NCHW = _sig((1, 1152, 16, 16))
_NHWC = _sig((1, 16, 16, 1152))
def _gemm_problem(arch: CudaArch) -> CublasLtLinearProblem:
    return CublasLtLinearProblem(arch, CublasLtDType.F32, 256, 1152, 588)


@dataclass(frozen=True, slots=True)
class PatchProjectionProblem:
    target_arch: CudaArch

    def __post_init__(self) -> None:
        if self.target_arch not in AOT_ARCHES:
            raise ValidationError("patch projection exact variant requires a delivered AOT architecture")

    @classmethod
    def from_inventory(
        cls, item: InventoryOp, *, target_arch: CudaArch
    ) -> "PatchProjectionProblem":
        if (
            not isinstance(item, InventoryOp)
            or item.status != RequirementStatus.REQUIRED
            or item.lowering_kind != LoweringKind.GEMM
            or item.opcode != "conv2d"
            or item.input_types != (_IMAGE, _WEIGHT, _BIAS)
            or item.output_types != (_NCHW,)
            or item.attributes
            != (("pads", (0, 0, 0, 0)), ("strides", (14, 14)))
        ):
            raise ValidationError(
                "patch projection anchor is outside the delivered exact envelope"
            )
        return cls(target_arch)


@dataclass(frozen=True, slots=True)
class PatchProjectionPayload:
    problem: PatchProjectionProblem
    module_bytes: int
    module_sha256: str
    cublaslt: CublasLtLinearPayload

    def __post_init__(self) -> None:
        if not isinstance(self.problem, PatchProjectionProblem):
            raise ValidationError("patch projection payload problem is invalid")
        _positive(self.module_bytes, "module bytes")
        _digest(self.module_sha256, "module SHA-256")
        if (
            not isinstance(self.cublaslt, CublasLtLinearPayload)
            or self.cublaslt.problem != _gemm_problem(self.problem.target_arch)
        ):
            raise ValidationError("patch projection needs its exact F32 cuBLASLt problem")

    @property
    def workspace_bytes(self) -> int:
        return PATCH_MATRIX_BYTES + self.cublaslt.workspace_bytes

    def to_bytes(self) -> bytes:
        header = PATCH_PROJECTION_HEADER.pack(
            PATCH_PROJECTION_HEADER_MAGIC,
            1,
            0,
            int(self.problem.target_arch),
            1,
            1,
            256,
            1,
            1,
            256,
            1,
            1,
            4,
            4,
            4,
            4,
            256,
            1,
            3,
            224,
            224,
            14,
            14,
            1152,
            16,
            16,
            0,
            602112,
            2709504,
            4608,
            1179648,
            PATCH_MATRIX_BYTES,
            self.module_bytes,
            bytes.fromhex(self.module_sha256),
            bytes(4),
        )
        return header + self.cublaslt.to_bytes()

    @classmethod
    def from_bytes(cls, data: bytes | memoryview) -> "PatchProjectionPayload":
        view = memoryview(data)
        if len(view) != PATCH_PROJECTION_PAYLOAD_SIZE:
            raise FormatError("patch projection payload must have its exact fixed size")
        fields = PATCH_PROJECTION_HEADER.unpack(view[:192])
        fixed = (
            1, 1, 256, 1, 1, 256, 1, 1, 4, 4, 4, 4, 256,
            1, 3, 224, 224, 14, 14, 1152, 16, 16, 0,
        )
        if (
            fields[0] != PATCH_PROJECTION_HEADER_MAGIC
            or fields[1:3] != (1, 0)
            or fields[3] not in AOT_ARCHES
            or fields[4:27] != fixed
            or fields[27:32]
            != (602112, 2709504, 4608, 1179648, PATCH_MATRIX_BYTES)
            or fields[32] <= 0
            or not any(fields[33])
            or any(fields[34])
        ):
            raise FormatError("patch projection payload is outside the delivered exact variant")
        try:
            parsed = cls(
                PatchProjectionProblem(CudaArch(fields[3])),
                fields[32],
                fields[33].hex(),
                CublasLtLinearPayload.from_bytes(view[192:]),
            )
        except (ValueError, ValidationError) as exc:
            raise FormatError(str(exc)) from exc
        if bytes(view) != parsed.to_bytes():
            raise FormatError("patch projection payload is not canonical")
        return parsed


@dataclass(frozen=True, slots=True)
class PatchProjectionLoweredCommand:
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
            "workspace_bytes": self.command.workspace_bytes,
            "capture_safe": self.command.capture_safe,
        }


@dataclass(frozen=True, slots=True)
class PatchProjectionPartialLowering:
    inventory_sha256: str
    schedule_sha256: str
    memory_plan_sha256: str
    capabilities: tuple[ProviderCapability, ...]
    commands: tuple[PatchProjectionLoweredCommand, ...]
    fused_execution_indices: tuple[int, ...]
    elided_execution_indices: tuple[int, ...]
    unhandled_execution_indices: tuple[int, ...]

    @property
    def complete(self) -> bool:
        return not self.unhandled_execution_indices

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": PATCH_PROJECTION_PARTIAL_LOWERING_SCHEMA,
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
                "workspace_bytes": max(
                    (item.command.workspace_bytes for item in self.commands), default=0
                ),
            },
            "capability_registry_sha256": hashlib.sha256(
                dump_provider_capabilities(self.capabilities).encode()
            ).hexdigest(),
            "commands": [item.to_dict() for item in self.commands],
            "fused_execution_indices": list(self.fused_execution_indices),
            "elided_execution_indices": list(self.elided_execution_indices),
            "unhandled_execution_indices": list(self.unhandled_execution_indices),
        }


def make_patch_projection_capabilities(
    inventory: LoweringInventory,
    binding: BuildBinding,
    *,
    target_arch: CudaArch,
) -> tuple[ProviderCapability, ...]:
    if not is_build_binding(binding, PatchProjectionProblem):
        raise ValidationError("patch projection binding is invalid")
    if binding.problem.target_arch != target_arch:
        raise ValidationError("patch projection binding target differs from capability target")
    result: dict[str, ProviderCapability] = {}
    for item in inventory.ops:
        try:
            PatchProjectionProblem.from_inventory(item, target_arch=target_arch)
        except ValidationError:
            continue
        capability = binding.capability_for(item)
        result.setdefault(capability.digest, capability)
    if not result:
        raise ValidationError("patch projection binding matched no inventory anchor")
    return tuple(sorted(result.values(), key=lambda item: item.digest))


def lower_patch_projection_commands(
    schedule: ExecutionSchedule,
    inventory: LoweringInventory,
    memory_plan: MemoryPlan,
    binding: BuildBinding,
    *,
    target_arch: CudaArch,
) -> PatchProjectionPartialLowering:
    inventory_sha = hashlib.sha256(dump_lowering_inventory(inventory).encode()).hexdigest()
    schedule_sha = hashlib.sha256(dump_execution_schedule(schedule).encode()).hexdigest()
    if schedule.inventory_sha256 != inventory_sha or memory_plan.schedule_sha256 != schedule_sha:
        raise ValidationError("patch projection stage identities do not match")
    capabilities = make_patch_projection_capabilities(
        inventory, binding, target_arch=target_arch
    )
    by_site = {item.site_id: item for item in inventory.ops}
    consumers: dict[int, list[ScheduledOp]] = {}
    for op in schedule.ops:
        for value_id in op.inputs:
            consumers.setdefault(value_id, []).append(op)
    entry_outputs = {value_id for _, value_id in schedule.entry_outputs}
    commands: list[PatchProjectionLoweredCommand] = []
    fused: set[int] = set()
    for conv in schedule.ops:
        item = by_site.get(conv.site)
        if item is None:
            continue
        try:
            PatchProjectionProblem.from_inventory(item, target_arch=target_arch)
        except ValidationError:
            continue
        if len(conv.inputs) != 3 or len(conv.outputs) != 1:
            raise ValidationError("patch projection conv arity is invalid")
        next_ops = consumers.get(conv.outputs[0], [])
        if len(next_ops) != 1:
            raise ValidationError("patch projection conv output is not exclusive")
        transpose = next_ops[0]
        if (
            transpose.invocation_id != conv.invocation_id
            or transpose.opcode != "transpose"
            or transpose.attributes != (("permutation", (0, 2, 3, 1)),)
            or len(transpose.outputs) != 1
            or schedule.values[transpose.outputs[0]].type != _NHWC
            or conv.outputs[0] in entry_outputs
        ):
            raise ValidationError("patch projection output layout chain is not exact")
        indices = (conv.execution_index, transpose.execution_index)
        if fused.intersection(indices):
            raise ValidationError("patch projection regions overlap")
        capability = binding.capability_for(item)
        commands.append(
            PatchProjectionLoweredCommand(
                conv.execution_index,
                conv.site,
                indices,
                ProviderCommand(
                    CommandTag.CUBLASLT_MATMUL,
                    capability.provider_id,
                    capability.abi_major,
                    capability.abi_minor,
                    capability.digest,
                    tuple(
                        CommandOperand(value_id, OperandAccess.READ)
                        for value_id in conv.inputs
                    )
                    + (CommandOperand(transpose.outputs[0], OperandAccess.WRITE),),
                    binding.payload().to_bytes(),
                    workspace_offset=0,
                    workspace_bytes=binding.payload().workspace_bytes,
                    capture_safe=capability.supports_capture,
                ),
            )
        )
        fused.update(indices)
    if not commands:
        raise ValidationError("patch projection found no complete region")
    elided = set(memory_plan.elided_ops)
    if fused & elided:
        raise ValidationError("patch projection overlaps a memory-elided op")
    unhandled = tuple(
        op.execution_index
        for op in schedule.ops
        if op.execution_index not in fused and op.execution_index not in elided
    )
    memory_sha = hashlib.sha256((_canonical(memory_plan.to_dict()) + "\n").encode()).hexdigest()
    return PatchProjectionPartialLowering(
        inventory_sha,
        schedule_sha,
        memory_sha,
        capabilities,
        tuple(commands),
        tuple(sorted(fused)),
        tuple(sorted(elided)),
        unhandled,
    )


def dump_patch_projection_partial_lowering(
    lowering: PatchProjectionPartialLowering,
) -> str:
    return _canonical(lowering.to_dict()) + "\n"


def _positive(value: object, label: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValidationError(f"patch projection {label} must be positive")


def _digest(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        or not any(character != "0" for character in value)
    ):
        raise ValidationError(f"patch projection {label} must be a SHA-256 digest")


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
