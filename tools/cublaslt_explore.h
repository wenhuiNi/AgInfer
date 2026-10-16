// Private implementation included in the offline selector's anonymous namespace.
// --explore-prefill: report every reconstructable, AlgoCheck-approved heuristic
// candidate of an eligible large-M BF16 GEMM with its synthetic Graph timing and
// its numerical difference from the first candidate. It never selects: changing
// the accumulation order needs model-level acceptance, not this report.
std::string Explore(const Request& r) {
  Resources ctx;
  Describe(ctx, r);
  if (!BenchmarkEligible(r, true)) return "null";
  std::array<cublasLtMatmulHeuristicResult_t, 32> heuristics{};
  int count = 0;
  Check(cublasLtMatmulAlgoGetHeuristic(ctx.handle, ctx.op, ctx.layouts[0], ctx.layouts[1],
      ctx.layouts[2], ctx.layouts[2], ctx.preference, heuristics.size(), heuristics.data(), &count));
  std::vector<Candidate> candidates;
  for (int index = 0; index < count; ++index) {
    if (heuristics[index].state != CUBLAS_STATUS_SUCCESS) continue;
    std::array<std::uint32_t, 9> config{};
    if (!Config(heuristics[index].algo, config)) continue;
    cublasLtMatmulAlgo_t reconstructed{};
    std::size_t workspace = 0;
    if (!Reconstruct(ctx, r, config, reconstructed) || !AlgoCheck(ctx, r, reconstructed, workspace)) continue;
    candidates.push_back({reconstructed, config, workspace, index});
  }
  Require(!candidates.empty(), "no reconstructable AlgoCheck candidate within declared envelope");

  constexpr int repeats = 8, rounds = 5;
  BenchResources b;
  Cuda(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking));
  Cuda(cudaEventCreate(&b.start)); Cuda(cudaEventCreate(&b.end));
  std::array<std::size_t, 5> sizes{};
  for (int i = 0; i < 3; ++i) sizes[i] = r.layouts[i].rows * r.layouts[i].cols * 2;
  sizes[3] = r.layouts[2].rows * 2; sizes[4] = r.workspace;
  std::uint32_t seed = 0x125ad4e7;
  for (int i = 0; i < 5; ++i) {
    if (!sizes[i]) continue;
    Cuda(cudaMalloc(&b.buffers[i], sizes[i]));
    if (i == 4) continue;
    std::vector<std::uint16_t> data(sizes[i] / 2);
    for (auto& x : data) {
      seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
      const float value = (static_cast<int>(seed % 2049) - 1024) / 4096.f;
      std::uint32_t bits; std::memcpy(&bits, &value, sizeof(bits));
      x = static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
    }
    Cuda(cudaMemcpyAsync(b.buffers[i], data.data(), sizes[i], cudaMemcpyHostToDevice, b.stream));
    Cuda(cudaStreamSynchronize(b.stream));
  }
  Check(cublasLtMatmulDescSetAttribute(ctx.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                      &b.buffers[3], sizeof(void*)));
  const float alpha = 1.f, beta = 0.f;
  auto launch = [&](std::size_t i) {
    return cublasLtMatmul(ctx.handle, ctx.op, &alpha, b.buffers[0], ctx.layouts[0],
        b.buffers[1], ctx.layouts[1], &beta, b.buffers[2], ctx.layouts[2], b.buffers[2],
        ctx.layouts[2], &candidates[i].algo, b.buffers[4], r.workspace, b.stream);
  };
  auto as_float = [](std::uint16_t x) {
    const std::uint32_t bits = std::uint32_t(x) << 16; float value; std::memcpy(&value, &bits, 4); return value;
  };
  std::vector<std::uint16_t> reference(sizes[2] / 2), output(reference.size());
  std::vector<cudaGraph_t> graphs(candidates.size(), nullptr);
  std::vector<cudaGraphExec_t> execs(candidates.size(), nullptr);
  struct Cleanup {
    std::vector<cudaGraph_t>& g; std::vector<cudaGraphExec_t>& e;
    ~Cleanup() { for (auto x : e) if (x) cudaGraphExecDestroy(x); for (auto x : g) if (x) cudaGraphDestroy(x); }
  } cleanup{graphs, execs};
  std::vector<double> max_diff(candidates.size()), rel_l2(candidates.size());
  std::vector<bool> exact(candidates.size());
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    Cuda(cudaMemsetAsync(b.buffers[2], 0xff, sizes[2], b.stream));
    Check(launch(i));
    Cuda(cudaMemcpyAsync(output.data(), b.buffers[2], sizes[2], cudaMemcpyDeviceToHost, b.stream));
    Cuda(cudaStreamSynchronize(b.stream));
    for (auto x : output) Require((x & 0x7f80) != 0x7f80, "nonfinite tactic output");
    if (i == 0) reference = output;
    exact[i] = output == reference;
    double num = 0, den = 0, worst = 0;
    for (std::size_t j = 0; j < output.size(); ++j) {
      const double d = double(as_float(output[j])) - as_float(reference[j]);
      num += d * d; den += double(as_float(reference[j])) * as_float(reference[j]);
      worst = std::max(worst, std::abs(d));
    }
    max_diff[i] = worst; rel_l2[i] = den > 0 ? std::sqrt(num / den) : 0;
    Cuda(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeThreadLocal));
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    for (int j = 0; j < repeats && status == CUBLAS_STATUS_SUCCESS; ++j) status = launch(i);
    const auto capture = cudaStreamEndCapture(b.stream, &graphs[i]);
    Check(status); Cuda(capture);
    Cuda(cudaGraphInstantiateWithFlags(&execs[i], graphs[i], 0));
  }
  std::vector<std::vector<float>> times(candidates.size());
  for (int round = 0; round < rounds; ++round) {
    for (std::size_t step = 0; step < candidates.size(); ++step) {
      const auto i = round % 2 ? candidates.size() - 1 - step : step;
      Cuda(cudaEventRecord(b.start, b.stream));
      Cuda(cudaGraphLaunch(execs[i], b.stream));
      Cuda(cudaEventRecord(b.end, b.stream)); Cuda(cudaEventSynchronize(b.end));
      float ms = 0; Cuda(cudaEventElapsedTime(&ms, b.start, b.end));
      Require(std::isfinite(ms) && ms > 0, "invalid tactic timing");
      times[i].push_back(ms * 1000.f / repeats);
    }
  }
  std::ostringstream out; out << std::setprecision(9);
  out << "{\"repeats\":" << repeats << ",\"rounds\":" << rounds << ",\"input\":\"synthetic-bf16-v1\","
      << "\"heuristic_count\":" << count << ",\"candidates\":[";
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    auto sorted = times[i]; std::sort(sorted.begin(), sorted.end());
    out << (i ? "," : "") << "{\"rank\":" << candidates[i].rank << ",\"algorithm\":[";
    for (std::size_t j = 0; j < candidates[i].config.size(); ++j) out << (j ? "," : "") << candidates[i].config[j];
    out << "],\"workspace_bytes\":" << candidates[i].workspace << ",\"median_us\":" << sorted[rounds / 2]
        << ",\"times_us\":[";
    for (std::size_t j = 0; j < times[i].size(); ++j) out << (j ? "," : "") << times[i][j];
    out << "],\"bit_exact\":" << (exact[i] ? "true" : "false") << ",\"max_abs_diff\":" << max_diff[i]
        << ",\"rel_l2\":" << rel_l2[i] << "}";
  }
  return out.str() + "]}";
}
