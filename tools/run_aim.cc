// Reference runner around the public C ABI: raw little-endian files in, raw
// files out. Used to compare other bindings against C++ byte for byte (L2).
//
//   aginfer_run MODEL.aim [--profile N] [--runs N]
//               --in PORT=FILE ... [--out PORT=FILE ...]
//
// PORT is a numeric port id or a diagnostic name (v2 plans carry no names;
// the AIM graph section maps names to ids). Every input port must be given. Outputs without --out are still bound (the
// v2 contract requires it) and discarded. Prints one JSON receipt line.
#include "aginfer/c_api.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void Ai(ai_status status, const ai_session* session = nullptr) {
  if (status == AI_STATUS_OK) return;
  const char* detail = session ? ai_session_last_error(session) : ai_last_error();
  throw Failure(std::string(ai_status_name(status)) + ": " + (detail ? detail : ""));
}

void Cu(cudaError_t status) {
  if (status != cudaSuccess) throw Failure(cudaGetErrorString(status));
}

std::vector<char> ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw Failure("cannot read " + path);
  return {std::istreambuf_iterator<char>(file), {}};
}

void WriteFile(const std::string& path, const std::vector<char>& data) {
  std::ofstream file(path, std::ios::binary);
  file.write(data.data(), static_cast<std::streamsize>(data.size()));
  if (!file) throw Failure("cannot write " + path);
}

std::pair<std::string, std::string> SplitAssignment(const std::string& text) {
  const auto at = text.find('=');
  if (at == std::string::npos || at == 0 || at + 1 == text.size())
    throw Failure("expected PORT=FILE, got " + text);
  return {text.substr(0, at), text.substr(at + 1)};
}

struct Port {
  ai_port_info info;
  void* data = nullptr;
};

// Finds the file given for a port by numeric id first, then by name.
const std::string* FileFor(const std::map<std::string, std::string>& files,
                           const ai_port_info& info) {
  auto found = files.find(std::to_string(info.port_id));
  if (found == files.end() && info.diagnostic_name && *info.diagnostic_name)
    found = files.find(info.diagnostic_name);
  return found == files.end() ? nullptr : &found->second;
}

void* Allocate(const ai_port_info& info) {
  void* data = nullptr;
  if (info.location == AI_MEMORY_HOST) Cu(cudaMallocHost(&data, info.byte_size));
  else Cu(cudaMalloc(&data, info.byte_size));
  return data;
}

void Free(const Port& port) {
  if (port.data == nullptr) return;
  if (port.info.location == AI_MEMORY_HOST) cudaFreeHost(port.data);
  else cudaFree(port.data);
}

int Run(int argc, char** argv) {
  if (argc < 2) throw Failure("usage: aginfer_run MODEL.aim [--profile N] [--runs N] "
                              "--in PORT=FILE ... [--out PORT=FILE ...]");
  uint32_t profile = AI_DEFAULT_PROFILE;
  uint64_t runs = 1;
  std::map<std::string, std::string> inputs, outputs;
  for (int i = 2; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) throw Failure("missing value after " + flag);
    const std::string value = argv[++i];
    if (flag == "--profile") profile = static_cast<uint32_t>(std::stoul(value));
    else if (flag == "--runs") runs = std::stoull(value);
    else if (flag == "--in" || flag == "--out") {
      auto [name, path] = SplitAssignment(value);
      auto& target = flag == "--in" ? inputs : outputs;
      if (!target.emplace(name, path).second) throw Failure("duplicate port " + name);
    } else {
      throw Failure("unknown option " + flag);
    }
  }
  if (runs == 0) throw Failure("--runs must be positive");

  ai_runtime* runtime = nullptr;
  ai_model* model = nullptr;
  ai_session* session = nullptr;
  std::vector<Port> ports;
  cudaStream_t stream = nullptr;
  auto cleanup = [&] {
    if (stream) cudaStreamSynchronize(stream);
    ai_session_destroy(session);
    for (const Port& port : ports) Free(port);
    if (stream) cudaStreamDestroy(stream);
    ai_model_destroy(model);
    ai_runtime_destroy(runtime);
  };
  try {
    Ai(ai_runtime_create(nullptr, &runtime));
    Ai(ai_model_load(argv[1], &model));
    ai_session_options options;
    ai_session_options_init(&options);
    options.profile_index = profile;
    Ai(ai_session_create(runtime, model, &options, &session));

    for (ai_port_kind kind : {AI_PORT_INPUT, AI_PORT_OUTPUT}) {
      uint32_t count = 0;
      Ai(ai_session_get_port_count(session, kind, &count), session);
      for (uint32_t index = 0; index < count; ++index) {
        Port port;
        ai_port_info_init(&port.info);
        Ai(ai_session_get_port_info(session, kind, index, &port.info), session);
        ports.push_back(port);
      }
    }

    size_t matched_inputs = 0, matched_outputs = 0;
    for (Port& port : ports) {
      const ai_port_info& info = port.info;
      const std::string name = std::to_string(info.port_id);
      port.data = Allocate(info);
      if (info.kind == AI_PORT_INPUT) {
        const std::string* path = FileFor(inputs, info);
        if (path == nullptr) throw Failure("input port " + name + " has no --in file");
        ++matched_inputs;
        const std::vector<char> data = ReadFile(*path);
        if (data.size() != info.byte_size)
          throw Failure("input port " + name + " expects " + std::to_string(info.byte_size) +
                        " bytes, file has " + std::to_string(data.size()));
        Cu(cudaMemcpy(port.data, data.data(), data.size(), cudaMemcpyDefault));
      } else {
        matched_outputs += FileFor(outputs, info) != nullptr;
      }
      ai_tensor_view view;
      ai_tensor_view_init(&view);
      view.dtype = info.dtype;
      view.location = info.location;
      view.rank = info.rank;
      view.shape = info.shape;
      view.stride = info.stride;
      view.data = port.data;
      view.byte_size = info.byte_size;
      Ai(info.kind == AI_PORT_INPUT ? ai_session_bind_input(session, info.port_id, &view)
                                    : ai_session_bind_output(session, info.port_id, &view),
         session);
    }
    if (matched_inputs != inputs.size() || matched_outputs != outputs.size())
      throw Failure("an --in/--out name does not match any port of its kind");
    Cu(cudaDeviceSynchronize());

    Ai(ai_session_prepare(session), session);
    Cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (uint64_t run = 0; run < runs; ++run) Ai(ai_session_enqueue(session, stream), session);
    Cu(cudaStreamSynchronize(stream));

    for (const Port& port : ports) {
      if (port.info.kind != AI_PORT_OUTPUT) continue;
      const std::string* path = FileFor(outputs, port.info);
      if (path == nullptr) continue;
      std::vector<char> data(port.info.byte_size);
      Cu(cudaMemcpy(data.data(), port.data, data.size(), cudaMemcpyDefault));
      WriteFile(*path, data);
    }

    ai_execution_info execution;
    ai_execution_info_init(&execution);
    Ai(ai_session_get_execution_info(session, 0, &execution), session);
    ai_cuda_graph_info graph;
    ai_cuda_graph_info_init(&graph);
    Ai(ai_session_get_cuda_graph_info(session, &graph), session);
    std::cout << "{\"runs\":" << runs
              << ",\"commands_per_enqueue\":" << execution.commands_per_enqueue
              << ",\"commands_submitted\":" << execution.commands_submitted
              << ",\"fallback_count\":" << execution.fallback_count
              << ",\"graph_nodes\":" << graph.node_count
              << ",\"graph_launches\":" << graph.launches << "}\n";
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return Run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "aginfer_run: " << error.what() << '\n';
    return 1;
  }
}
