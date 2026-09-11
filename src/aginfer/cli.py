from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .aim import AimReader
from .checkpoint import resolve_source
from .errors import AgInferError
from .processor_assets import inspect_source_asset_contract
from .source_manifest import build_source_manifest
from .source_package import open_source_package


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aginfer",
        description="Compile, inspect and verify experimental AgInfer artifacts",
    )
    parser.add_argument("--version", action="version", version="aginfer 0.1.0 (experimental AIM schema 2.0)")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser("inspect", help="verify and display an AIM manifest")
    inspect_parser.add_argument("aim", type=Path)
    inspect_parser.add_argument("--no-payload-checksums", action="store_true")

    compile_parser = commands.add_parser("compile", help="compile an offline source checkpoint to a candidate AIM")
    compile_parser.add_argument("source", type=Path)
    compile_parser.add_argument("--frontend", choices=["pi05"], default="pi05")
    compile_parser.add_argument("--cubin", type=Path, required=True)
    compile_parser.add_argument("--kernel-build-record", type=Path, required=True)
    compile_parser.add_argument("--algorithms", type=Path, required=True)
    compile_parser.add_argument("--output", type=Path, required=True)
    compile_parser.add_argument("--scratch", type=Path)
    compile_parser.add_argument("--selection-report", type=Path)
    compile_parser.add_argument("--fp8-recipe", type=Path,
        help="experimental digest-bound selection of BF16 linears to quantize offline; requires accuracy validation")
    compile_parser.add_argument("--fp8-library", type=Path,
        help="built static FP8 archive identity to record for this experimental candidate")
    compile_parser.add_argument("--fuse-fp8-producers", action="store_true",
        help="experimental packed GELU/mul to FP8 fusion; model performance acceptance still required")
    compile_parser.add_argument("--constant-evaluator", type=Path,
        help="fold eligible constant-only commands offline with the native CUDA evaluator")
    compile_parser.add_argument("--fuse-gelu-mul", action="store_true",
        help="fuse exclusive BF16 GELU(tanh)/multiply while preserving intermediate rounding")
    compile_parser.add_argument("--fuse-residual", action="store_true",
        help="fuse exclusive BF16 multiply/add while preserving product rounding")
    compile_parser.add_argument("--resident-kv", action="store_true",
        help="reuse prefix KV backing and overwrite only the current suffix")
    compile_parser.add_argument("--interleave-shared-calls", action="store_true",
        help="candidate layer-major ordering of independent shared-weight calls; replan liveness offline")
    compile_parser.add_argument("--packed-linears", type=Path,
        help="explicit fixed algorithms for shared-call pack/GEMM/unpack candidates; includes copy cost")

    selection_parser = commands.add_parser("select-algorithms", help="select fixed algorithms offline with native cuBLASLt AlgoCheck")
    selection_parser.add_argument("source", type=Path)
    selection_parser.add_argument("--cubin", type=Path, required=True)
    selection_parser.add_argument("--selector", type=Path, required=True)
    selection_parser.add_argument("--output", type=Path, required=True)
    selection_parser.add_argument("--report", type=Path, required=True)
    selection_parser.add_argument("--resident-kv", action="store_true",
        help="select against the resident prefix/suffix cache program")
    selection_parser.add_argument("--fuse-projections", action="store_true",
        help="offline merge three shared-input small-row BF16 projections")
    compile_parser.add_argument("--fuse-projections", action="store_true",
        help="use the same projection fusion policy as algorithm selection")
    for subparser in (compile_parser, selection_parser):
        subparser.add_argument("--fuse-f32-projections", action="store_true",
            help="candidate F32 shared-input projections with widened BF16 weights and nonzero biases")
        subparser.add_argument("--fuse-prefill-kv", action="store_true",
            help="candidate fusion of two narrower equal-width BF16 projections, preserving the wider projection")
        subparser.add_argument("--fuse-prefill-qkv", action="store_true",
            help="candidate shared-input BF16 QKV fusion up to 2048 rows; validate full model including split cost")
        subparser.add_argument("--bf16-large-linears", action="store_true",
            help="candidate BF16 GEMMs with F32 boundaries; changes precision and requires model validation")
        subparser.add_argument("--fuse-ffn", action="store_true",
            help="merge BF16 gate/up projections (up to 2048 rows) and consume packed output in fused GELU/mul")
    selection_parser.add_argument("--workspace-limit", type=int, default=4 * 1024 * 1024,
        help="offline linear/patch GEMM workspace cap in bytes (default: 4194304)")
    selection_parser.add_argument("--benchmark-small-gemm", action="store_true",
        help="offline synthetic Graph timing of up to four small-row BF16 tactics; requires model E2E validation")
    selection_parser.add_argument("--benchmark-prefill-gemm", action="store_true",
        help="offline synthetic Graph timing of up to four 129..2048-row BF16 tactics; requires model E2E validation")
    selection_parser.add_argument("--benchmark-prefill-tiles", action="store_true",
        help="offline capability-checked BF16 tile/stage search, at most three new candidates; requires model validation")
    selection_parser.add_argument("--grouped-softmax", action="store_true",
        help="select four-warp small-row BF16 softmax; prefix, vision and QK/PV algorithms unchanged")

    verify_parser = commands.add_parser("verify", help="validate v2 executable payloads and compiler identities without CUDA execution")
    verify_parser.add_argument("aim", type=Path)
    verify_parser.add_argument("--require-build-record", action="store_true")

    source_parser = commands.add_parser(
        "source-manifest",
        help="inspect checkpoint assets and write a lightweight source manifest",
    )
    source_parser.add_argument("source")
    source_parser.add_argument("--revision", help="optional Hub revision or local source label")
    source_parser.add_argument("--offline", action="store_true")
    source_parser.add_argument("--output", type=Path)

    contract_parser = commands.add_parser(
        "source-contract",
        help="validate and display model IO, processor, state, and external asset contracts",
    )
    contract_parser.add_argument("source")
    contract_parser.add_argument("--revision", help="optional Hub revision or local source label")
    contract_parser.add_argument("--offline", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "compile":
            from .compiler.pipeline import compile_source
            output = compile_source(args.source, output=args.output, cubin_path=args.cubin,
                kernel_record_path=args.kernel_build_record, algorithms_path=args.algorithms,
                frontend=args.frontend, scratch=args.scratch, selection_report_path=args.selection_report,
                fuse_projections=args.fuse_projections, resident_kv=args.resident_kv,
                constant_evaluator=args.constant_evaluator, fuse_gelu_mul=args.fuse_gelu_mul,
                fuse_ffn=args.fuse_ffn, fuse_residual=args.fuse_residual,
                bf16_large_linears=args.bf16_large_linears,
                fp8_recipe_path=args.fp8_recipe, fp8_library_path=args.fp8_library,
                fuse_fp8_producers=args.fuse_fp8_producers, fuse_prefill_qkv=args.fuse_prefill_qkv, fuse_prefill_kv=args.fuse_prefill_kv, fuse_f32_projections=args.fuse_f32_projections,
                interleave_shared_calls=args.interleave_shared_calls, packed_linears_path=args.packed_linears)
        elif args.command == "select-algorithms":
            from .compiler.selection import select_source_algorithms
            output = select_source_algorithms(args.source, cubin_path=args.cubin, selector_path=args.selector,
                output=args.output, report_path=args.report, workspace_limit=args.workspace_limit,
                fuse_projections=args.fuse_projections, resident_kv=args.resident_kv, fuse_ffn=args.fuse_ffn,
                benchmark_small_gemm=args.benchmark_small_gemm, benchmark_prefill_gemm=args.benchmark_prefill_gemm,
                grouped_softmax=args.grouped_softmax,
                bf16_large_linears=args.bf16_large_linears,
                benchmark_prefill_tiles=args.benchmark_prefill_tiles, fuse_prefill_qkv=args.fuse_prefill_qkv, fuse_prefill_kv=args.fuse_prefill_kv, fuse_f32_projections=args.fuse_f32_projections)
        elif args.command == "verify":
            from .compiler.verify import verify_artifact
            output = verify_artifact(args.aim, require_build_record=args.require_build_record)
        elif args.command == "inspect":
            info = AimReader.read(args.aim, verify_payloads=not args.no_payload_checksums)
            output = {
                "path": str(info.path),
                "schema": f"{info.schema_major}.{info.schema_minor}",
                "runtime_abi": info.runtime_abi,
                "platform": info.platform.triple,
                "cuda_arches": [variant.arch.name_string for variant in info.variants],
                "file_size": info.file_size,
                "file_sha256": info.file_sha256,
                "manifest": info.manifest,
                "graph": info.graph,
                "tensor_count": info.tensors.get("count"),
                "compatibility": {
                    "cuda_driver": [
                        info.compatibility.cuda_driver_min,
                        info.compatibility.cuda_driver_max,
                    ],
                    "cuda_runtime": [
                        info.compatibility.cuda_runtime_min,
                        info.compatibility.cuda_runtime_max,
                    ],
                    "providers": [
                        {
                            "id": provider.provider_id,
                            "abi_min": provider.abi_min,
                            "abi_max": provider.abi_max,
                        }
                        for provider in info.compatibility.providers
                    ],
                },
            }
        elif args.command == "source-manifest":
            root, revision = resolve_source(args.source, args.revision, args.offline)
            manifest = build_source_manifest(root, revision=revision)
            if args.output is not None:
                manifest.write(args.output)
            namespace_counts: dict[str, int] = {}
            for tensor in manifest.tensors:
                namespace_counts[tensor.namespace] = namespace_counts.get(tensor.namespace, 0) + 1
            output = {
                "source": manifest.source,
                "revision": manifest.revision,
                "asset_count": len(manifest.assets),
                "tensor_count": len(manifest.tensors),
                "tensor_namespaces": namespace_counts,
                "output": str(args.output) if args.output is not None else None,
            }
        else:
            source = open_source_package(
                args.source,
                revision=args.revision,
                offline=args.offline,
            )
            contract = inspect_source_asset_contract(source)
            output = {
                "source": source.manifest.source,
                "revision": source.manifest.revision,
                "source_type": contract.source_type,
                "asset_count": len(source.manifest.assets),
                "tensor_count": len(source.manifest.tensors),
                "input_features": [
                    {"name": item.name, "type": item.kind, "shape": list(item.shape)}
                    for item in contract.input_features
                ],
                "output_features": [
                    {"name": item.name, "type": item.kind, "shape": list(item.shape)}
                    for item in contract.output_features
                ],
                "pipelines": [
                    {
                        "namespace": pipeline.namespace,
                        "name": pipeline.name,
                        "source_asset_id": pipeline.source_asset_id,
                        "steps": [
                            {
                                "index": step.index,
                                "registry_name": step.registry_name,
                                "state_asset_id": step.state_asset_id,
                            }
                            for step in pipeline.steps
                        ],
                    }
                    for pipeline in contract.pipelines
                ],
                "external_requirements": [
                    {
                        "kind": requirement.kind,
                        "locator": requirement.locator,
                        "requested_by": requirement.requested_by,
                    }
                    for requirement in contract.external_requirements
                ],
            }
        print(json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True))
        return 0
    except (AgInferError, ValueError, OSError) as exc:
        print(f"aginfer: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
