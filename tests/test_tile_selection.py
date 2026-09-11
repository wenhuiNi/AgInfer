from copy import deepcopy
import unittest
from aginfer.compiler.selection import checked_results, linear_request, select_source_algorithms
from aginfer.errors import ValidationError
from aginfer.providers.cublaslt import CublasLtLinearProblem,CublasLtDType
from aginfer.schema import CudaArch


def fixture():
    request=linear_request(CublasLtLinearProblem(CudaArch.SM120,CublasLtDType.BF16,968,32768,2048),1)
    configs=[[21,24,1,0,0,0,9,0,0],[21,18,1,0,0,0,12,0,0]]
    item=dict(algorithm=configs[1],workspace_bytes=0,selected_index=1,candidate_count=2,algo_check=True,
        tile_search=dict(baseline_heuristic_rank=2,tile_ids=[18,24],stage_ids=[9,12],algorithms=configs,workspaces=[0,0]),
        benchmark=dict(repeats=8,input='synthetic-bf16-v1',candidates=[
            dict(rank=0,matches_baseline=True,times_us=[100,101,99]),
            dict(rank=1,matches_baseline=True,times_us=[90,91,89])]))
    return request,dict(schema='aginfer.lt-selection-probe.v4',arch=120,cublaslt_version=120803,cuda_driver_version=13000,results=[item])


class TileSelectionTests(unittest.TestCase):
    def test_config_identity_and_conservative_timing(self):
        r,p=fixture();out=checked_results(p,[r],tiles=True)
        self.assertEqual(out[0][0].tile_id,18)
        for field in ('capability','config','chosen','workspace','timing','indices','duplicate'):
            bad=deepcopy(p);b=bad['results'][0]
            if field=='capability': b['tile_search']['stage_ids']=[9]
            if field=='config': b['tile_search']['algorithms'][1][2]=2
            if field=='chosen': b['selected_index']=0
            if field=='workspace': b['tile_search']['workspaces'][1]=256
            if field=='timing': b['benchmark']['candidates'][1]['times_us']=[90,102,89]
            if field=='indices': b['benchmark']['candidates'][1]['rank']=3
            if field=='duplicate': b['tile_search']['algorithms'][1]=b['tile_search']['algorithms'][0]
            with self.subTest(field=field),self.assertRaises(ValidationError): checked_results(bad,[r],tiles=True)
        with self.assertRaises(ValidationError): checked_results(p,[r],prefill=True)

    def test_small_or_noneligible_shapes_are_not_timed(self):
        r,p=fixture();r=linear_request(CublasLtLinearProblem(CudaArch.SM120,CublasLtDType.BF16,968,2048,2048),1)
        b=p['results'][0];b.update(selected_index=0,candidate_count=1,tile_search=None,benchmark=None)
        checked_results(p,[r],tiles=True)
        with self.assertRaisesRegex(ValidationError,'benchmark mode'):
            select_source_algorithms('missing',cubin_path='missing',selector_path='missing',output='missing',report_path='missing',
                benchmark_prefill_tiles=True,benchmark_prefill_gemm=True)
