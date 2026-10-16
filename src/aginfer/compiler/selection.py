"""Offline, correctness-unvalidated cuBLASLt heuristic selection.

The native helper optionally times bounded synthetic GEMMs, never model data.
The runtime continues to consume only fixed canonical payloads.
"""
import hashlib
import json
import math
from pathlib import Path
import subprocess

from .identity import canonical, compiler_identity, digest, file_identity
from .native import FixedAlgorithms
from ..aim import _validate_cubin, _reject_ptx
from ..errors import ValidationError
from ..ir import dump_program
from ..lowering import build_lowering_inventory, dump_lowering_inventory
from ..providers.cublaslt import CublasLtAlgorithm, CublasLtDType, CublasLtLinearPayload, CublasLtLinearProblem
from ..providers.patch_projection import PatchProjectionProblem
from ..providers.rounded_attention import RoundedAttentionPayload
from ..recipes import Pi05SourceFrontend
from ..schema import AOT_ARCHES, CudaArch
from ..source_package import open_source_package

POLICY = "heuristic-first-reconstructable.v1"
BENCHMARK_POLICY = "synthetic-bf16-small-gemm-graph.v1"
PREFILL_BENCHMARK_POLICY = "synthetic-bf16-prefill-gemm-graph.v1"
TILE_BENCHMARK_POLICY = "synthetic-bf16-prefill-tiles-graph.v1"
WORKSPACE_LIMIT = 4 * 1024 * 1024


def validate_workspace_limit(value):
    if type(value) is not int or not 0 <= value <= 64 * 1024 * 1024:
        raise ValidationError("selection workspace limit must be 0..67108864 bytes")
    return value


def linear_request(problem, compute, workspace_limit=WORKSPACE_LIMIT):
    m, n, k = problem.m, problem.n, problem.k
    return {"dtype": int(problem.dtype), "compute": compute, "bias": 1, "batch": 1,
        "trans_a": 1, "trans_b": 0, "layouts": [[k, n, k, 0], [k, m, k, 0], [n, m, n, 0]],
        "workspace_limit": validate_workspace_limit(workspace_limit), "alignments": [256, 256, 256]}


def attention_requests(payload):
    q, k, heads, dim = payload.query_length, payload.key_length, payload.query_heads, payload.head_dim
    vision = payload.variant >= 3
    ld = heads * dim if vision else dim
    requests = []
    for qk in (True, False):
        layouts = [[dim, k, ld, dim if vision else 0],
            [dim if qk else k, q, ld if qk else k, (dim if vision else q * dim) if qk else q * k],
            [k if qk else dim, q, k if qk else heads * dim, q * k if qk else dim]]
        # cuBLAS preferences must also respect each strided batch's address.
        alignments = [math.gcd(16, x[3] * (4 if vision else 2)) for x in layouts]
        requests.append({"dtype": 1 if vision else 2, "compute": 1, "bias": 0,
            "batch": heads, "trans_a": int(qk), "trans_b": 0, "layouts": layouts,
            "workspace_limit": 0, "alignments": alignments})
    return requests


def encode_requests(requests):
    if not isinstance(requests, list) or not 1 <= len(requests) <= 256:
        raise ValidationError("invalid selection request count")
    lines = [f"AGINFER_LT_SELECT_V1 {len(requests)}"]
    for r in requests:
        numbers = [r[k] for k in ("dtype", "compute", "bias", "batch", "trans_a", "trans_b")]
        numbers += [x for layout in r["layouts"] for x in layout]
        numbers += [r["workspace_limit"], *r["alignments"]]
        if len(numbers) != 22 or any(type(x) is not int or x < 0 for x in numbers):
            raise ValidationError("invalid selection request fields")
        lines.append(" ".join(map(str, numbers)))
    return "\n".join(lines) + "\n"


def benchmark_eligible(r, *, prefill=False):
    a, b, c = r['layouts']
    return (r['dtype'] == 2 and r['compute'] == 1 and r['bias'] == 1 and r['batch'] == 1
        and r['trans_a'] == 1 and r['trans_b'] == 0 and (129 if prefill else 2) <= b[1] <= (2048 if prefill else 128)
        and a[0] >= 256 and a[1] >= 256 and all(x[2] == x[0] for x in (a,b,c))
        and r['alignments'] == [256]*3
        and 2*(a[0]*a[1]+b[0]*b[1]+c[0]*c[1]+c[0])+r['workspace_limit'] <= (256 if prefill else 128)*1024*1024)


def validate_benchmark(item, request, *, prefill=False):
    bench = item['benchmark']
    if not benchmark_eligible(request, prefill=prefill):
        if bench is not None:
            raise ValidationError('timing outside selected bounded GEMM envelope')
        return
    if (not isinstance(bench, dict) or set(bench) != {'repeats','input','candidates'}
            or type(bench['repeats']) is not int or bench['repeats'] != 8
            or bench['input'] != 'synthetic-bf16-v1' or not isinstance(bench['candidates'], list)
            or not 1 <= len(bench['candidates']) <= 4):
        raise ValidationError('invalid bounded GEMM timing receipt')
    chosen, best, baseline, previous = None, None, None, -1
    for i, c in enumerate(bench['candidates']):
        if (not isinstance(c, dict) or set(c) != {'rank','matches_baseline','times_us'}
                or type(c['rank']) is not int or not previous < c['rank'] < item['candidate_count']
                or type(c['matches_baseline']) is not bool or not isinstance(c['times_us'], list)
                or len(c['times_us']) != (3 if c['matches_baseline'] else 0)
                or any(type(t) not in (int,float) or not math.isfinite(t) or t <= 0 for t in c['times_us'])
                or (i == 0 and not c['matches_baseline'])):
            raise ValidationError('invalid bounded GEMM candidate timing')
        previous = c['rank']
        if not c['matches_baseline']:
            continue
        times = c['times_us']; median = sorted(times)[1]
        if i == 0:
            baseline, best, chosen = times, median, c['rank']
        elif (median < .98*sorted(baseline)[1] and median < best
              and all(a < b for a,b in zip(times,baseline))):
            best, chosen = median, c['rank']
    if chosen != item['heuristic_rank']:
        raise ValidationError('selected tactic differs from conservative timing policy')


def tile_benchmark_eligible(request):
    return benchmark_eligible(request,prefill=True) and request['layouts'][0][0]*request['layouts'][0][1]>=2**24


def normalize_tile_result(item, request):
    """Validate v4 provenance, then reuse the conservative timing judge."""
    fields={'algorithm','workspace_bytes','selected_index','candidate_count','algo_check','benchmark','tile_search'}
    if not isinstance(item,dict) or set(item)!=fields:
        raise ValidationError('invalid tile search result')
    meta=item['tile_search']; count=item['candidate_count']; chosen=item['selected_index']
    if type(count) is not int or not 1<=count<=4 or type(chosen) is not int or not 0<=chosen<count:
        raise ValidationError('invalid tile candidate count/index')
    if tile_benchmark_eligible(request):
        if (not isinstance(meta,dict) or set(meta)!={'baseline_heuristic_rank','tile_ids','stage_ids','algorithms','workspaces'}
                or type(meta['baseline_heuristic_rank']) is not int or not 0<=meta['baseline_heuristic_rank']<32):
            raise ValidationError('missing tile capability provenance')
        for key in ('tile_ids','stage_ids'):
            if (not isinstance(meta[key],list) or not 1<=len(meta[key])<=1024
                    or any(type(x) is not int or not 0<=x<2**31 for x in meta[key])):
                raise ValidationError('invalid tile capability IDs')
        configs,workspaces=meta['algorithms'],meta['workspaces']
        if (not isinstance(configs,list) or len(configs)!=count or not isinstance(workspaces,list) or len(workspaces)!=count
                or any(not isinstance(c,list) or len(c)!=9 or any(type(x) is not int for x in c) for c in configs)
                or any(type(x) is not int or not 0<=x<=request['workspace_limit'] for x in workspaces)):
            raise ValidationError('invalid tile candidate configurations')
        if len({tuple(c) for c in configs})!=count:
            raise ValidationError('duplicate tile candidate')
        for c in configs:
            CublasLtAlgorithm(*c)
        for c in configs[1:]:
            if (any(c[i]!=configs[0][i] for i in (0,2,3,4,5,7,8))
                    or c[1] not in meta['tile_ids'] or c[6] not in meta['stage_ids']
                    or c[1] not in (20,18,17) or c[6] not in (8,12,15)):
                raise ValidationError('tile search changed an undeclared algorithm field')
        if item['algorithm']!=configs[chosen] or item['workspace_bytes']!=workspaces[chosen]:
            raise ValidationError('selected tile differs from timed configuration')
        bench=item['benchmark']
        if (not isinstance(bench,dict) or not isinstance(bench.get('candidates'),list)
                or len(bench['candidates'])!=count
                or [c.get('rank') if isinstance(c,dict) else None for c in bench['candidates']]!=list(range(count))):
            raise ValidationError('tile timing does not cover exact candidate indices')
    elif meta is not None or count!=1 or chosen!=0:
        raise ValidationError('tile search outside its prefill envelope')
    return {**{k:v for k,v in item.items() if k not in ('selected_index','tile_search')},'heuristic_rank':chosen}


def _cubin_arch(cubin):
    """The single delivered architecture a CUBIN was built for."""
    for arch in sorted(AOT_ARCHES):
        try:
            _validate_cubin(cubin, arch, "selection input")
        except ValidationError:
            continue
        return arch
    raise ValidationError("selection CUBIN does not target a delivered architecture")


def checked_results(probe, requests, *, benchmark=False, prefill=False, tiles=False,
                    expected_arch=None, cublaslt_version=None):
    if tiles:
        prefill=True
    if prefill:
        benchmark = True
    fields = {"schema", "arch", "cublaslt_version", "cuda_driver_version", "results"}
    if (not isinstance(probe, dict) or set(probe) != fields
            or probe["schema"] != f"aginfer.lt-selection-probe.v{4 if tiles else 3 if prefill else 2 if benchmark else 1}"
            or type(probe["arch"]) is not int or probe["arch"] not in AOT_ARCHES
            or (expected_arch is not None and probe["arch"] != expected_arch)
            or type(probe["cublaslt_version"]) is not int or probe["cublaslt_version"] <= 0
            or (cublaslt_version is not None and probe["cublaslt_version"] != cublaslt_version)
            or type(probe["cuda_driver_version"]) is not int or probe["cuda_driver_version"] <= 0
            or not isinstance(probe["results"], list) or len(probe["results"]) != len(requests)):
        raise ValidationError("selection helper returned incompatible target/version/count")
    result = []
    for r, item in zip(requests, probe["results"]):
        if tiles:
            item=normalize_tile_result(item,r)
        fields = {"algorithm", "workspace_bytes", "heuristic_rank", "candidate_count", "algo_check"}
        if benchmark:
            fields.add('benchmark')
        if (not isinstance(item, dict) or set(item) != fields
                or item["algo_check"] is not True
                or not isinstance(item["algorithm"], list) or len(item["algorithm"]) != 9
                or any(type(x) is not int for x in item["algorithm"])
                or type(item["workspace_bytes"]) is not int or not 0 <= item["workspace_bytes"] <= r["workspace_limit"]
                or type(item["heuristic_rank"]) is not int or type(item["candidate_count"]) is not int
                or not 0 <= item["heuristic_rank"] < item["candidate_count"] <= 32):
            raise ValidationError("selection helper returned an invalid AlgoCheck result")
        if benchmark:
            if tiles and not tile_benchmark_eligible(r):
                if item['benchmark'] is not None:
                    raise ValidationError('tile timing outside its large-weight envelope')
            else:
                validate_benchmark(item, r, prefill=prefill)
        result.append((CublasLtAlgorithm(*item["algorithm"]), item["workspace_bytes"]))
    return result


def selection_requests(algorithms, workspace_limit=WORKSPACE_LIMIT):
    result = [linear_request(x.problem, x.compute_mode, workspace_limit) for x in algorithms.linear]
    result.append(linear_request(algorithms.patch.problem, algorithms.patch.compute_mode, workspace_limit))
    for x in algorithms.attention:
        result.extend(attention_requests(x))
    return result


def validate_selection_report(report, selection, cubin, program_sha256=None):
    fields = {"schema", "policy", "compiler", "selector", "module", "program_sha256", "inventory_sha256",
        "requests", "probe", "fixed_algorithms", "selection_sha256", "numerical_validation", "capture_validation", "timing", "report_sha256"}
    if (not isinstance(report, dict) or set(report) != fields
            or report["schema"] != "aginfer.offline-selection.v1" or report["policy"] not in (POLICY, BENCHMARK_POLICY, PREFILL_BENCHMARK_POLICY, TILE_BENCHMARK_POLICY)
            or report["report_sha256"] != digest({k: v for k, v in report.items() if k != "report_sha256"})
            or report["fixed_algorithms"] != selection or report["selection_sha256"] != digest(selection)
            or report["module"] != {"bytes": len(cubin), "sha256": hashlib.sha256(cubin).hexdigest()}
            or report["numerical_validation"] != "not_run" or report["capture_validation"] != "not_run"
            or report["timing"] != ("not_run" if report["policy"] == POLICY else report["policy"])
            or (program_sha256 is not None and report["program_sha256"] != program_sha256)):
        raise ValidationError("selection report does not bind this candidate/module/program")
    compiler = report["compiler"]
    if (not isinstance(compiler, dict) or not isinstance(compiler.get("files"), dict)
            or not compiler["files"] or compiler.get("sha256") != digest(compiler["files"])):
        raise ValidationError("invalid selector compiler identity")
    selector = report["selector"]
    if (not isinstance(selector, dict) or set(selector) != {"bytes", "sha256"}
            or type(selector["bytes"]) is not int or selector["bytes"] <= 0
            or not isinstance(selector["sha256"], str) or len(selector["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in selector["sha256"])):
        raise ValidationError("invalid selection helper identity")
    for key in ("program_sha256", "inventory_sha256"):
        value = report[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValidationError("invalid selection graph identity")
    algorithms = FixedAlgorithms.from_dict(selection)
    for p in algorithms.linear + (algorithms.patch,):
        compute = 1 if p is algorithms.patch or p.problem.dtype == CublasLtDType.BF16 else 2
        if p.alignments != (256,) * 5 or p.compute_mode != compute:
            raise ValidationError("selection payload differs from precision/alignment policy")
    if not isinstance(report["requests"], list) or not report["requests"] or not isinstance(report["requests"][0], dict):
        raise ValidationError("invalid selection descriptors")
    limit = validate_workspace_limit(report["requests"][0].get("workspace_limit"))
    expected = selection_requests(algorithms, limit)
    if canonical(report["requests"]) != canonical(expected):
        raise ValidationError("selection descriptors differ from fixed payloads")
    results = checked_results(report["probe"], expected, benchmark=report['policy'] == BENCHMARK_POLICY,
                              prefill=report['policy'] == PREFILL_BENCHMARK_POLICY,
                              tiles=report['policy'] == TILE_BENCHMARK_POLICY,
                              expected_arch=int(algorithms.target_arch),
                              cublaslt_version=algorithms.patch.cublaslt_version)
    index = 0
    for p in algorithms.linear + (algorithms.patch,):
        if (p.algorithm, p.workspace_bytes) != results[index]:
            raise ValidationError("linear payload differs from AlgoCheck selection")
        index += 1
    for p in algorithms.attention:
        for config in (p.qk_algorithm, p.pv_algorithm):
            if (CublasLtAlgorithm(*config), 0) != results[index]:
                raise ValidationError("attention payload differs from AlgoCheck selection")
            index += 1
    return report


def select_source_algorithms(source_path, *, cubin_path, selector_path, output, report_path, workspace_limit=WORKSPACE_LIMIT,
                             fuse_projections=False, resident_kv=False, fuse_ffn=False, benchmark_small_gemm=False,
                             grouped_softmax=False, bf16_large_linears=False, benchmark_prefill_gemm=False,
                             benchmark_prefill_tiles=False, fuse_prefill_qkv=False, fuse_prefill_kv=False, fuse_f32_projections=False):
    if type(grouped_softmax) is not bool:
        raise ValidationError('grouped-softmax must be boolean')
    if type(benchmark_small_gemm) is not bool:
        raise ValidationError('benchmark-small-gemm must be boolean')
    if (type(benchmark_prefill_gemm) is not bool or type(benchmark_prefill_tiles) is not bool
            or sum((benchmark_prefill_gemm,benchmark_small_gemm,benchmark_prefill_tiles))>1):
        raise ValidationError('choose at most one boolean GEMM benchmark mode')
    policy = TILE_BENCHMARK_POLICY if benchmark_prefill_tiles else PREFILL_BENCHMARK_POLICY if benchmark_prefill_gemm else BENCHMARK_POLICY if benchmark_small_gemm else POLICY
    validate_workspace_limit(workspace_limit)
    output, report_path = Path(output), Path(report_path)
    if output.resolve() == report_path.resolve() or any(x.exists() or not x.parent.is_dir() for x in (output, report_path)):
        raise ValidationError("selection outputs must be distinct new files in existing directories")
    cubin_path = Path(cubin_path)
    if cubin_path.stat().st_size > 256 * 1024 * 1024:
        raise ValidationError("selection CUBIN exceeds size limit")
    cubin = cubin_path.read_bytes()
    arch = _cubin_arch(cubin)
    _reject_ptx(cubin, "selection input")
    source = open_source_package(str(source_path), offline=True)
    program = Pi05SourceFrontend().import_program(source).program
    if fuse_projections or fuse_ffn or fuse_prefill_qkv or fuse_prefill_kv or fuse_f32_projections:
        from .projection_fusion import fuse_projections as transform
        program = transform(program, qkv=fuse_projections or fuse_prefill_qkv, ffn=fuse_ffn, prefill_qkv=fuse_prefill_qkv, prefill_kv=fuse_prefill_kv, f32_qkv=fuse_f32_projections).program
    if resident_kv:
        from .resident_kv import make_kv_resident
        program = make_kv_resident(program).program
    if bf16_large_linears:
        from .linear_precision import bf16_large_linears as transform_precision
        program, _ = transform_precision(program)
    inventory = build_lowering_inventory(program)
    problems = sorted({CublasLtLinearProblem.from_inventory(x, target_arch=arch)
        for x in inventory.ops if x.opcode == "linear"}, key=lambda p: (int(p.dtype), p.m, p.n, p.k))
    patch_problems = set()
    for x in inventory.ops:
        if x.opcode == "conv2d":
            PatchProjectionProblem.from_inventory(x, target_arch=arch)
            weight = x.input_types[1].shape
            patch_problems.add(CublasLtLinearProblem(arch, CublasLtDType.F32,
                math.prod(x.output_types[0].shape[2:]), weight[0], math.prod(weight[1:])))
    if not problems or len(patch_problems) != 1:
        raise ValidationError("source does not have a supported linear/patch selection inventory")
    patch_problem = next(iter(patch_problems))
    module_sha = hashlib.sha256(cubin).hexdigest()
    # Placeholder version/algorithms only shape the requests; the probe fills both.
    attention = [RoundedAttentionPayload(arch, variant, len(cubin), module_sha,
        1, (0,) * 9, (0,) * 9, 4 if grouped_softmax and variant==1 else 1) for variant in (1, 2, 4)]
    computes = [2 if x.dtype == CublasLtDType.F32 else 1 for x in problems] + [1]
    all_linear = problems + [patch_problem]
    requests = [linear_request(p, compute, workspace_limit) for p, compute in zip(all_linear, computes)]
    for p in attention:
        requests.extend(attention_requests(p))
    selector_path = Path(selector_path).resolve()
    selector_identity = file_identity(selector_path)
    try:
        flag = ["--benchmark-prefill-tiles"] if benchmark_prefill_tiles else ["--benchmark-prefill-gemm"] if benchmark_prefill_gemm else ["--benchmark-small-gemm"] if benchmark_small_gemm else []
        run = subprocess.run([str(selector_path)] + flag, input=encode_requests(requests),
            capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValidationError(f"offline selection helper could not run: {exc}") from exc
    if run.returncode != 0:
        raise ValidationError(f"offline selection helper refused: {run.stderr[:2048].strip()}")
    if len(run.stdout) > 1024 * 1024 or file_identity(selector_path) != selector_identity:
        raise ValidationError("selection helper output exceeds limit or binary changed")
    try:
        probe = json.loads(run.stdout)
    except ValueError as exc:
        raise ValidationError("selection helper returned invalid JSON") from exc
    results = checked_results(probe, requests, benchmark=benchmark_small_gemm, prefill=benchmark_prefill_gemm,
                              tiles=benchmark_prefill_tiles, expected_arch=int(arch))
    version = probe["cublaslt_version"]
    linear = [CublasLtLinearPayload(p, version, result[0], result[1], 256, 256, 256, 256, 256, compute)
        for p, compute, result in zip(all_linear, computes, results)]
    offset = len(all_linear)
    def config(index):
        return tuple(probe["results"][index]["algorithm"])
    attention = [RoundedAttentionPayload(arch, p.variant, len(cubin), module_sha,
        version, config(offset + i * 2), config(offset + i * 2 + 1),p.softmax_warps) for i, p in enumerate(attention)]
    selection = {"schema": "aginfer.fixed-algorithms.v1", "linear": [p.to_bytes().hex() for p in linear[:-1]],
        "patch": linear[-1].to_bytes().hex(), "attention": [p.to_bytes().hex() for p in attention]}
    report = {"schema": "aginfer.offline-selection.v1", "policy": policy, "compiler": compiler_identity(),
        "selector": selector_identity, "module": {"bytes": len(cubin), "sha256": module_sha},
        "program_sha256": hashlib.sha256(dump_program(program).encode()).hexdigest(),
        "inventory_sha256": hashlib.sha256(dump_lowering_inventory(inventory).encode()).hexdigest(),
        "requests": requests, "probe": probe, "fixed_algorithms": selection, "selection_sha256": digest(selection),
        "numerical_validation": "not_run", "capture_validation": "not_run",
        "timing": "not_run" if policy == POLICY else policy}
    report["report_sha256"] = digest(report)
    validate_selection_report(report, selection, cubin, report["program_sha256"])
    # Exclusive creation: never truncate an existing user's selection or receipt.
    with output.open("xb") as f:
        f.write(canonical(selection))
    with report_path.open("xb") as f:
        f.write(canonical(report))
    return {"status": "algorithms_selected_not_numerically_validated", "problems": len(requests),
        "selection": file_identity(output), "report_sha256": report["report_sha256"], "policy": policy}
