#ifndef AGINFER_DEV_OPS_H_
#define AGINFER_DEV_OPS_H_

/* Development single-command API (libaginfer_dev). NOT part of the deployment
 * ABI: it is unstable and only guaranteed to match the Python package from the
 * same build. Commands are prepared by the same code as deployment sessions,
 * so executing a plan command by command reproduces a session bit for bit. */

#include "aginfer/c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AI_DEV_OPS_ABI_VERSION 1u
#define AI_DEV_COMMAND_RECORD_BYTES 96u

typedef struct ai_dev_context ai_dev_context; /* CUDA context + loaded AOT CUBIN */
typedef struct ai_dev_command ai_dev_command; /* one prepared command */

/* access uses the command-stream values: 1 read, 2 write, 3 read-write. */
typedef struct ai_dev_buffer {
  uint32_t struct_size;
  uint32_t struct_version;
  void* data;
  uint64_t bytes;
  uint32_t access;
  uint32_t reserved;
} ai_dev_buffer;

uint32_t ai_dev_ops_abi_version(void);
void ai_dev_buffer_init(ai_dev_buffer* value);

/* cuda_arch must equal the active device; cubin is copied by the driver. */
ai_status ai_dev_context_create(uint32_t cuda_arch, const void* cubin, uint64_t cubin_bytes,
                                ai_dev_context** out);
/* Destroy every command of a context before the context. */
void ai_dev_context_destroy(ai_dev_context* context);

/* record is one 96-byte command-stream record; its stream-relative operand and
 * payload offsets are ignored. Buffer addresses are frozen into the command.
 * workspace may be null when the record declares no workspace. Prepare also
 * runs the library preflight (record, never launch). */
ai_status ai_dev_command_prepare(ai_dev_context* context, const uint8_t* record,
                                 const uint8_t* payload, uint64_t payload_bytes,
                                 const ai_dev_buffer* operands, uint32_t operand_count,
                                 const ai_dev_buffer* workspace, ai_dev_command** out);
/* Launch only; capturable into a CUDA graph. Not safe for concurrent use. */
ai_status ai_dev_command_execute(ai_dev_command* command, void* cuda_stream);
void ai_dev_command_destroy(ai_dev_command* command);

/* Thread-local message for the last failed ai_dev_* call. */
const char* ai_dev_last_error(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* AGINFER_DEV_OPS_H_ */
