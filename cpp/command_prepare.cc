#include "command_prepare.h"

#include <algorithm>
#include <cstdint>
#include <string>
#ifdef AGINFER_HAS_CUDA_PROVIDERS
#include <cuda_runtime_api.h>
#endif

namespace aginfer::internal {
namespace {
Status Invalid(const std::string& text) { return Status(StatusCode::kInvalidArgument, text); }
bool Overlap(const CommandBuffer& a, const CommandBuffer& b) {
  auto x = reinterpret_cast<std::uintptr_t>(a.data), y = reinterpret_cast<std::uintptr_t>(b.data);
  return x <= y ? y - x < a.bytes : x - y < b.bytes;
}
}  // namespace

Status PrepareCommand(const CommandRecordView& record, std::span<const std::uint8_t> payload,
    std::span<const CommandBuffer> operands, const CommandBuffer& workspace,
    const CommandModule& module, std::unique_ptr<PreparedCommand>* output) {
  if (output == nullptr) return Invalid("command output is null");
  if (payload.size() != record.payload_size || operands.size() != record.operand_count)
    return Invalid("command payload or operand count differs from its record");
  if (workspace.bytes != record.workspace_bytes || (workspace.bytes && workspace.data == nullptr))
    return Invalid("command workspace differs from its record");
  for (const auto& operand : operands)
    if (operand.data == nullptr || operand.bytes == 0)
      return Invalid("command references unavailable value storage");
  for (std::size_t a = 0; a < operands.size(); ++a)
    for (std::size_t b = a + 1; b < operands.size(); ++b)
      if ((operands[a].access != CommandOperandAccess::kRead || operands[b].access != CommandOperandAccess::kRead)
          && Overlap(operands[a], operands[b]))
        return Invalid("command input/output ranges overlap");
  return PrepareProviderCommand(record, payload, operands, workspace, module, output);
}

Status PreflightLibraries(std::span<const std::unique_ptr<PreparedCommand>> commands) {
#ifdef AGINFER_HAS_CUDA_PROVIDERS
  if (std::none_of(commands.begin(), commands.end(),
      [](const auto& c){return c->NeedsLibraryPreflight();})) return Status::Ok();
  struct Capture {
    cudaStream_t stream=nullptr;
    cudaGraph_t graph=nullptr;
    ~Capture(){if(graph)cudaGraphDestroy(graph);if(stream)cudaStreamDestroy(stream);}
  } capture;
  auto checked=[](cudaError_t error) {
    return error==cudaSuccess ? Status::Ok() : Status(StatusCode::kCudaError,
        std::string("library initialization preflight: ")+cudaGetErrorString(error));
  };
  auto status=checked(cudaStreamCreateWithFlags(&capture.stream,cudaStreamNonBlocking));
  if(!status.ok())return status;
  status=checked(cudaStreamBeginCapture(capture.stream,cudaStreamCaptureModeThreadLocal));
  if(!status.ok())return status;
  // Capture constructs nodes only: input contents are never read and no model
  // state/output is modified. It must not increment the submission ledger.
  for(const auto& command:commands) {
    if(!command->NeedsLibraryPreflight())continue;
    status=command->Execute(capture.stream);
    if(!status.ok())break;
  }
  const auto ended=checked(cudaStreamEndCapture(capture.stream,&capture.graph));
  if(!status.ok())return status;
  return ended;
#else
  (void)commands;
  return Status::Ok();
#endif
}

}  // namespace aginfer::internal
