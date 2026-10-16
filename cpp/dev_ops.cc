#include "aginfer/dev_ops.h"

#include "command_prepare.h"
#include "command_stream.h"
#include "cuda_driver.h"
#include "sha256.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

using aginfer::internal::CommandBuffer;
using aginfer::internal::CommandModule;
using aginfer::internal::CommandOperandAccess;
using aginfer::internal::CommandRecordView;
using aginfer::internal::CudaDriver;
using aginfer::internal::CuModule;
using aginfer::internal::PreparedCommand;
using aginfer::internal::Status;
using aginfer::internal::StatusCode;

struct ai_dev_context {
  std::unique_ptr<CudaDriver> driver;
  CuModule module = nullptr;
  CommandModule identity;
  ~ai_dev_context() {
    if (driver && module) {
      driver->MakeCurrent();
      driver->UnloadModule(module);
    }
  }
};

struct ai_dev_command {
  std::unique_ptr<PreparedCommand> command;
  ai_dev_context* context = nullptr;
};

namespace {
thread_local std::string g_dev_last_error;

ai_status Fail(const Status& status) {
  g_dev_last_error = status.message();
  return static_cast<ai_status>(status.code());
}
ai_status Fail(StatusCode code, const std::string& message) { return Fail(Status(code, message)); }

bool ValidBuffer(const ai_dev_buffer& buffer) {
  return buffer.struct_size >= sizeof(ai_dev_buffer) && buffer.struct_version == AI_STRUCT_VERSION_1 &&
         buffer.reserved == 0 && buffer.access >= 1 && buffer.access <= 3;
}
}  // namespace

extern "C" {

uint32_t ai_dev_ops_abi_version(void) { return AI_DEV_OPS_ABI_VERSION; }

void ai_dev_buffer_init(ai_dev_buffer* value) {
  if (value == nullptr) return;
  *value = ai_dev_buffer{};
  value->struct_size = sizeof(ai_dev_buffer);
  value->struct_version = AI_STRUCT_VERSION_1;
  value->access = static_cast<uint32_t>(CommandOperandAccess::kRead);
}

ai_status ai_dev_context_create(uint32_t cuda_arch, const void* cubin, uint64_t cubin_bytes,
                                ai_dev_context** out) {
  if (out == nullptr || cubin == nullptr || cubin_bytes == 0)
    return Fail(StatusCode::kInvalidArgument, "dev context needs a CUBIN and an output");
  *out = nullptr;
  auto created = CudaDriver::Create(cuda_arch);
  if (!created.ok()) return Fail(created.status());
  auto context = std::make_unique<ai_dev_context>();
  context->driver = std::make_unique<CudaDriver>(std::move(created).value());
  auto loaded = context->driver->LoadModule(cubin);
  if (!loaded.ok()) return Fail(loaded.status());
  context->module = loaded.value();
  aginfer::internal::Sha256 hash;
  hash.Update(static_cast<const std::uint8_t*>(cubin), cubin_bytes);
  context->identity = CommandModule{cuda_arch, cubin_bytes, hash.Final(), context->driver.get(),
                                    context->module};
  *out = context.release();
  return AI_STATUS_OK;
}

void ai_dev_context_destroy(ai_dev_context* context) { delete context; }

ai_status ai_dev_command_prepare(ai_dev_context* context, const uint8_t* record,
                                 const uint8_t* payload, uint64_t payload_bytes,
                                 const ai_dev_buffer* operands, uint32_t operand_count,
                                 const ai_dev_buffer* workspace, ai_dev_command** out) {
  if (context == nullptr || record == nullptr || out == nullptr ||
      (payload == nullptr && payload_bytes) || (operands == nullptr && operand_count))
    return Fail(StatusCode::kInvalidArgument, "dev command prepare has a null argument");
  *out = nullptr;
  auto status = context->driver->MakeCurrent();
  if (!status.ok()) return Fail(status);
  CommandRecordView view;
  aginfer::internal::DecodeCommandRecord(record, &view);
  if (std::any_of(record + 88, record + AI_DEV_COMMAND_RECORD_BYTES, [](uint8_t b) { return b != 0; }))
    return Fail(StatusCode::kInvalidArgument, "command record reserved bytes are not zero");
  std::vector<CommandBuffer> buffers;
  buffers.reserve(operand_count);
  for (uint32_t i = 0; i < operand_count; ++i) {
    if (!ValidBuffer(operands[i]))
      return Fail(StatusCode::kInvalidArgument, "dev operand " + std::to_string(i) + " is invalid");
    buffers.push_back({operands[i].data, operands[i].bytes,
                       static_cast<CommandOperandAccess>(operands[i].access)});
  }
  CommandBuffer scratch;
  if (workspace != nullptr) {
    if (!ValidBuffer(*workspace)) return Fail(StatusCode::kInvalidArgument, "dev workspace is invalid");
    scratch = {workspace->data, workspace->bytes, CommandOperandAccess::kReadWrite};
  }
  auto command = std::make_unique<ai_dev_command>();
  command->context = context;
  status = aginfer::internal::PrepareCommand(view, {payload, static_cast<std::size_t>(payload_bytes)},
                                             buffers, scratch, context->identity, &command->command);
  if (!status.ok()) return Fail(status);
  status = aginfer::internal::PreflightLibraries({&command->command, 1});
  if (!status.ok()) return Fail(status);
  *out = command.release();
  return AI_STATUS_OK;
}

ai_status ai_dev_command_execute(ai_dev_command* command, void* cuda_stream) {
  if (command == nullptr) return Fail(StatusCode::kInvalidArgument, "dev command is null");
  auto status = command->command->Execute(cuda_stream);
  if (!status.ok()) return Fail(status);
  return AI_STATUS_OK;
}

void ai_dev_command_destroy(ai_dev_command* command) {
  if (command == nullptr) return;
  command->context->driver->MakeCurrent();
  delete command;
}

const char* ai_dev_last_error(void) { return g_dev_last_error.c_str(); }

}  // extern "C"
