#pragma once

#include <cstdint>

namespace aginfer::internal {

// Architectures with delivered AOT kernel payloads (the CUBIN target). The
// payload records its arch; providers require it to equal the loaded module's.
inline bool IsAotArch(std::uint32_t arch) { return arch == 89 || arch == 120; }

}  // namespace aginfer::runtime
