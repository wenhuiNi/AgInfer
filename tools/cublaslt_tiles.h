// Private offline selection helpers. Capabilities are queried, never assumed.
std::vector<std::uint32_t> CapabilityIds(const cublasLtMatmulAlgo_t& algo,
                                        cublasLtMatmulAlgoCapAttributes_t attribute) {
  std::size_t bytes=0, written=0;
  Check(cublasLtMatmulAlgoCapGetAttribute(&algo,attribute,nullptr,0,&bytes));
  Require(bytes && bytes<=4096 && bytes%sizeof(std::uint32_t)==0,"invalid algorithm capability extent");
  std::vector<std::uint32_t> result(bytes/sizeof(std::uint32_t));
  Check(cublasLtMatmulAlgoCapGetAttribute(&algo,attribute,result.data(),bytes,&written));
  Require(written==bytes,"short algorithm capabilities");
  return result;
}
std::string TileCandidates(Resources& ctx, const Request& r, std::vector<Candidate>& candidates) {
  const auto baseline=candidates.at(0);
  const auto tiles=CapabilityIds(baseline.algo,CUBLASLT_ALGO_CAP_TILE_IDS);
  const auto stages=CapabilityIds(baseline.algo,CUBLASLT_ALGO_CAP_STAGES_IDS);
  candidates[0].rank=0; // v4 uses candidate indices, not fabricated heuristic ranks.
  for(std::uint32_t tile:{CUBLASLT_MATMUL_TILE_128x128,CUBLASLT_MATMUL_TILE_128x64,CUBLASLT_MATMUL_TILE_64x128}) {
    if(tile==baseline.config[1] || std::find(tiles.begin(),tiles.end(),tile)==tiles.end())continue;
    for(std::uint32_t stage:{CUBLASLT_MATMUL_STAGES_32x2,CUBLASLT_MATMUL_STAGES_32x6,CUBLASLT_MATMUL_STAGES_64x3}) {
      if(std::find(stages.begin(),stages.end(),stage)==stages.end())continue;
      auto candidate=baseline;
      if(cublasLtMatmulAlgoConfigSetAttribute(&candidate.algo,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile))!=CUBLAS_STATUS_SUCCESS ||
         cublasLtMatmulAlgoConfigSetAttribute(&candidate.algo,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stage,sizeof(stage))!=CUBLAS_STATUS_SUCCESS)continue;
      cublasLtMatmulHeuristicResult_t checked{};
      if(cublasLtMatmulAlgoCheck(ctx.handle,ctx.op,ctx.layouts[0],ctx.layouts[1],ctx.layouts[2],ctx.layouts[2],
          &candidate.algo,&checked)!=CUBLAS_STATUS_SUCCESS || checked.state!=CUBLAS_STATUS_SUCCESS || checked.workspaceSize>r.workspace)continue;
      auto expected=baseline.config;expected[1]=tile;expected[6]=stage;
      if(!Config(candidate.algo,candidate.config) || candidate.config!=expected)continue;
      candidate.workspace=checked.workspaceSize;candidate.rank=candidates.size();
      candidates.push_back(candidate);break; // At most three new bodies, nine AlgoChecks.
    }
  }
  std::ostringstream out;
  auto list=[&](const auto& values){out<<'[';for(std::size_t i=0;i<values.size();++i)out<<(i?",":"")<<values[i];out<<']';};
  out<<"{\"baseline_heuristic_rank\":"<<baseline.rank<<",\"tile_ids\":";list(tiles);
  out<<",\"stage_ids\":";list(stages);out<<",\"algorithms\":[";
  for(std::size_t i=0;i<candidates.size();++i){if(i)out<<',';list(candidates[i].config);}
  out<<"],\"workspaces\":[";
  for(std::size_t i=0;i<candidates.size();++i)out<<(i?",":"")<<candidates[i].workspace;
  return out.str()+"]}";
}
