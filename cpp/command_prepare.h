#pragma once

#include "providers/dispatch.h"

#include <memory>
#include <span>

namespace aginfer::internal {

// The single-command half of Prepare, shared by ExecutableSession and the dev
// single-command API (dev_ops.cc) so both validate and construct commands the
// same way. Callers resolve operand storage; this checks the record against
// the payload/operands/workspace, rejects overlapping writes and builds the
// provider command. It never launches work.
Status PrepareCommand(const CommandRecordView& record, std::span<const std::uint8_t> payload,
    std::span<const CommandBuffer> operands, const CommandBuffer& workspace,
    const CommandModule& module, std::unique_ptr<PreparedCommand>* output);

// Records (never launches) the library calls of commands that defer module
// initialization to their first submission, on a temporary capture stream.
Status PreflightLibraries(std::span<const std::unique_ptr<PreparedCommand>> commands);

}  // namespace aginfer::internal
