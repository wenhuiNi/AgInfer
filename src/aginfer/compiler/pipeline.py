"""Source-to-AIM candidate compilation. No input executable plan is accepted."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import platform
import tempfile

from .identity import canonical, compiler_identity, digest, file_identity, read_json
from .native import FixedAlgorithms, lower_native_program
from ..aim import AimWriter, Compatibility, FileVariantPayload, ProviderRequirement, _validate_cubin, _reject_ptx
from ..errors import ValidationError
from ..executable import ExecutablePlan, compile_executable_plan
from ..ir import dump_program
from ..lowering import dump_execution_schedule, dump_lowering_inventory
from ..lowering.memory import dump_memory_plan
from ..packed_weights import pack_command_weights
from ..recipes import Pi05SourceFrontend
from ..schema import AOT_ARCHES, CudaArch, Platform
from ..source_package import open_source_package


def validate_kernel_record(record, cubin):
    """Check a kernel build record against its CUBIN; returns the target arch."""
    fields = {"schema", "arch", "module", "sources", "nvcc", "flags", "contains_ptx", "build_sha256"}
    if not isinstance(record, dict) or set(record) != fields or record["schema"] != "aginfer.kernel-build.v1":
        raise ValidationError("missing or unsupported kernel build record")
    identity = {"bytes": len(cubin), "sha256": hashlib.sha256(cubin).hexdigest()}
    arch = record["arch"]
    if (record["module"] != identity or type(arch) is not int or arch not in AOT_ARCHES
            or record["contains_ptx"] is not False
            or record["flags"] != ["-cubin", f"-arch=sm_{arch}", "--std=c++17"]
            or record["build_sha256"] != digest({k: v for k, v in record.items() if k != "build_sha256"})):
        raise ValidationError("kernel build record differs from the requested CUBIN/target")
    if (not isinstance(record["sources"], dict) or not record["sources"]
            or not isinstance(record["nvcc"], dict)
            or not isinstance(record["nvcc"].get("version"), str)):
        raise ValidationError("incomplete kernel source/toolchain identity")
    for name, item in record["sources"].items():
        if (not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts
                or not isinstance(item, dict) or set(item) != {"bytes", "sha256"}
                or type(item["bytes"]) is not int or item["bytes"] <= 0
                or not isinstance(item["sha256"], str) or len(item["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in item["sha256"])):
            raise ValidationError("invalid kernel source identity")
    _validate_cubin(cubin, CudaArch(arch), "compiler input")
    _reject_ptx(cubin, "compiler input")
    return CudaArch(arch)


@dataclass(frozen=True)
class NativeBuild:
    """Everything an AIM variant holds, before it is written. Files live in a
    temporary directory that exists only inside ``build_source``."""
    arch: CudaArch
    cubin: bytes
    cubin_path: Path
    plan: ExecutablePlan
    plan_path: Path
    weights_path: Path
    weights_bytes: int
    entry_inputs: tuple
    entry_outputs: tuple
    value_count: int
    manifest: dict
    summary: dict


def compile_source(source_path, *, output, **options):
    """Compile a checkpoint to a candidate AIM; ``options`` are those of ``build_source``."""
    output = Path(output)
    if output.exists():
        raise ValidationError("compile output already exists; choose a new artifact path")
    if not output.parent.is_dir():
        raise ValidationError("compile output directory does not exist")
    with build_source(source_path, **options) as build:
        info = AimWriter.write_streaming(output, platform=Platform.LINUX_X86_64_GNU,
            manifest=build.manifest,
            graph={"inputs": list(build.entry_inputs), "outputs": list(build.entry_outputs)},
            tensors={"count": build.value_count},
            compatibility=Compatibility(cuda_driver_min=13000, cuda_runtime_min=12080,
                cuda_runtime_max=12999, providers=(ProviderRequirement(1, 12, 12),)),
            variants=(FileVariantPayload(build.arch, build.cubin_path, build.weights_path, build.plan_path),))
    return {"status": "compiled_candidate", "build_sha256": build.manifest["build_sha256"],
        "aim_checksum": info.file_sha256, "file": file_identity(output), **build.summary}


@contextmanager
def build_source(source_path, *, cubin_path, kernel_record_path, algorithms_path,
                 frontend="pi05", scratch=None, selection_report_path=None, fuse_projections=False, resident_kv=False,
                 constant_evaluator=None, fuse_gelu_mul=False, fuse_ffn=False, fuse_residual=False,
                 bf16_large_linears=False, fp8_recipe_path=None, fp8_library_path=None,
                 fuse_fp8_producers=False, fuse_prefill_qkv=False, fuse_prefill_kv=False, fuse_f32_projections=False,
                 interleave_shared_calls=False, packed_linears_path=None):
    """Run the whole offline build (lowering, folding, weight packing, plan) without
    writing an AIM. Yields a ``NativeBuild``; the dynamic mode executes it directly."""
    if frontend != "pi05":
        raise ValidationError("no delivered source frontend for this request")
    if fuse_fp8_producers and (fp8_recipe_path is None or not fuse_ffn):
        raise ValidationError('FP8 producer fusion requires an explicit FP8 recipe and packed FFN fusion')
    cubin_path = Path(cubin_path)
    if cubin_path.stat().st_size > 256 * 1024 * 1024:
        raise ValidationError("CUBIN exceeds compilation size limit")
    cubin = cubin_path.read_bytes()
    kernel_record = read_json(kernel_record_path)
    arch = validate_kernel_record(kernel_record, cubin)
    selection = read_json(algorithms_path)
    algorithms = FixedAlgorithms.from_dict(selection)
    if algorithms.target_arch != arch:
        raise ValidationError("fixed algorithms target a different architecture than the CUBIN")
    packed_linears = ()
    if packed_linears_path is not None:
        from .packed_linears import read_packed_algorithms
        packed_linears = read_packed_algorithms(read_json(packed_linears_path))
    source = open_source_package(str(source_path), offline=True)
    imported = Pi05SourceFrontend().import_program(source)
    program, constants, fusion = imported.program, source.constants, None
    if fuse_projections or fuse_ffn or fuse_prefill_qkv or fuse_prefill_kv or fuse_f32_projections:
        from .projection_fusion import fuse_projections as transform, FusionConstantView
        fusion = transform(program, qkv=fuse_projections or fuse_prefill_qkv, ffn=fuse_ffn, prefill_qkv=fuse_prefill_qkv, prefill_kv=fuse_prefill_kv, f32_qkv=fuse_f32_projections)
        program = fusion.program
        constants = FusionConstantView(source.constants, fusion.constants)
    resident = None
    if resident_kv:
        from .resident_kv import make_kv_resident
        resident = make_kv_resident(program)
        program = resident.program
    precision = None
    if bf16_large_linears:
        from .linear_precision import bf16_large_linears as transform_precision
        program, precision = transform_precision(program)
    fp8 = None
    if fp8_recipe_path is not None:
        from .fp8_precision import apply_fp8_recipe
        if fp8_library_path is None or selection_report_path is not None:
            raise ValidationError('FP8 candidate requires its static library; regenerate precision-specific selection receipts')
        library = Path(fp8_library_path)
        with library.open('rb') as handle:
            if handle.read(8) != b'!<arch>\n':
                raise ValidationError('FP8 provider requires a built static archive')
        library_identity = file_identity(library)
        program, constants, fp8 = apply_fp8_recipe(program, constants, read_json(fp8_recipe_path))
        fp8['static_library'] = library_identity
        fp8['runtime_identity_enforced'] = False
    elif fp8_library_path is not None:
        raise ValidationError('FP8 library without an explicit precision recipe')
    selection_report = None
    if selection_report_path is not None:
        from .selection import validate_selection_report
        selection_report = validate_selection_report(read_json(selection_report_path), selection, cubin,
            hashlib.sha256(dump_program(program).encode()).hexdigest())
    source_files = {asset.path: file_identity(source.assets.root / asset.path) for asset in source.manifest.assets}
    inventory, schedule, memory, commands, literals, capabilities, placements = lower_native_program(
        program, cubin, algorithms, include_placements=True, fuse_gelu_mul=fuse_gelu_mul,
        fuse_ffn=fuse_ffn, fuse_residual=fuse_residual, fuse_fp8_producers=fuse_fp8_producers,
        interleave_shared_calls=interleave_shared_calls, packed_linears=packed_linears)
    with tempfile.TemporaryDirectory(prefix="aginfer-compile-", dir=scratch) as temporary:
        root = Path(temporary)
        # Freeze the exact kernel bytes read above against concurrent source edits.
        frozen_cubin = root / "module.cubin"
        frozen_cubin.write_bytes(cubin)
        computed, folding = None, None
        if constant_evaluator is not None:
            from .constant_folding import fold_native_constants
            memory, commands, computed, folding = fold_native_constants(root,
                evaluator=constant_evaluator, cubin_path=frozen_cubin, schedule=schedule,
                memory=memory, commands=commands, placements=placements, inventory=inventory,
                constants=constants, literals=literals)
            used = {cmd.capability_digest for cmd in commands.commands}
            capabilities = tuple(cap for cap in capabilities if cap.digest in used)
        from .constant_casts import fold_constant_casts
        memory, commands, widened, cast_report = fold_constant_casts(schedule, memory, commands, placements)
        used = {cmd.capability_digest for cmd in commands.commands}
        capabilities = tuple(cap for cap in capabilities if cap.digest in used)
        weights = pack_command_weights(root / "weights.bin", schedule, memory, inventory, commands,
            constants=constants, literal_materialization=literals, computed_constants=computed,
            widened_constants=widened)
        plan = compile_executable_plan(schedule, memory, commands, weights.spans, weights_bytes=weights.byte_size)
        plan_path = root / "plan.bin"
        plan_path.write_bytes(plan.data)
        after = {asset.path: file_identity(source.assets.root / asset.path) for asset in source.manifest.assets}
        if after != source_files:
            raise ValidationError("checkpoint changed during compilation")
        if fp8 is not None and file_identity(library) != library_identity:
            raise ValidationError('FP8 provider library changed during compilation')
        cap_records = {cap.digest: cap.to_dict() for cap in capabilities}
        build = {"schema": "aginfer.candidate-build.v1", "frontend": Pi05SourceFrontend.frontend_id,
            "compiler": compiler_identity(), "python": platform.python_version(),
            "source_files": source_files, "kernel_build": kernel_record,
            "fixed_algorithms": selection,
            "program_sha256": hashlib.sha256(dump_program(program).encode()).hexdigest(),
            "inventory_sha256": hashlib.sha256(dump_lowering_inventory(inventory).encode()).hexdigest(),
            "schedule_sha256": hashlib.sha256(dump_execution_schedule(schedule).encode()).hexdigest(),
            "memory_sha256": hashlib.sha256(dump_memory_plan(memory).encode()).hexdigest(),
            "command_stream_sha256": hashlib.sha256(commands.to_bytes()).hexdigest(),
            "plan_sha256": hashlib.sha256(plan.data).hexdigest(),
            "weights": {"bytes": weights.byte_size, "sha256": weights.sha256},
            "capabilities": cap_records,
            "validation": {"status": "not_run", "capture_verified": False, "performance_claim": None}}
        if fusion is not None:
            build["projection_fusion"] = fusion.report()
        if interleave_shared_calls:
            from .call_interleave import POLICY
            prioritized = [p for p in placements if p.scheduling_priority is not None]
            build['command_scheduling'] = {'policy': POLICY, 'prioritized_commands': len(prioritized),
                'invocations': sorted({schedule.ops[p.execution_index].invocation_id for p in prioritized}),
                'changes_arithmetic': False, 'model_validation': 'not_run'}
        if packed_linears:
            build['packed_linears'] = {'schema': 'aginfer.packed-linear-algorithms.v1',
                'payloads': [p.to_bytes().hex() for p in packed_linears],
                'groups': sum(p.command.payload.startswith(b'AIBLM1\0\0') for p in placements),
                'model_validation': 'not_run'}
        if resident is not None:
            build["resident_kv"] = resident.report()
        if folding is not None:
            build["constant_folding"] = folding
        if cast_report is not None:
            build["constant_casts"] = cast_report
        if precision is not None:
            build["linear_precision"] = precision
        if fp8 is not None:
            fp8['fuse_packed_producers'] = bool(fuse_fp8_producers)
            build['fp8_precision'] = fp8
        if fusion is not None or resident is not None or precision is not None or fp8 is not None:
            build["source_program_sha256"] = hashlib.sha256(dump_program(imported.program).encode()).hexdigest()
        if selection_report is not None:
            build["algorithm_selection"] = selection_report
        manifest = {"status": "unvalidated_candidate", "build": build, "build_sha256": digest(build)}
        yield NativeBuild(arch, cubin, frozen_cubin, plan, plan_path, Path(weights.path), weights.byte_size,
            tuple(schedule.entry_inputs), tuple(schedule.entry_outputs), len(schedule.values), manifest,
            {"commands": len(commands.commands), "capabilities": len(capabilities),
             "arena_bytes": memory.arena_bytes, "workspace_bytes": commands.workspace_bytes,
             "validation": "not_run"})
