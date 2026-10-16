# Development single-command API (dynamic mode)

`libaginfer_dev.so` (CMake option `AGINFER_BUILD_DEV_OPS`, default ON) exposes
the per-command half of session Prepare through `include/aginfer/dev_ops.h`. It
is a development interface, not part of the deployment ABI: it may change
between builds and only has to match the Python package of the same build. The
deployment library `libaginfer.so` exports no `ai_dev_*` symbol.

## Shared prepare

`ExecutableSession::Prepare` and `ai_dev_command_prepare` call the same
`PrepareCommand` (`cpp/command_prepare.h`): record/payload/operand/workspace
consistency, overlapping-write refusal and provider construction, followed by
the same library preflight (record, never launch). A command run through the
dev API is therefore prepared exactly as in a session. Execute only launches
and can be captured into a CUDA graph.

- `ai_dev_context_create(arch, cubin, bytes)` creates the CUDA context for the
  exact device architecture and loads the AOT CUBIN; its hash is the module
  identity every payload is checked against.
- `ai_dev_command_prepare` takes one 96-byte command-stream record (its
  stream-relative operand and payload offsets are ignored), the payload, one
  `ai_dev_buffer` per operand (address, bytes, access) and the workspace. Buffer
  addresses are frozen into the prepared command.
- Errors return an `ai_status`; `ai_dev_last_error` holds the thread-local text.
- Commands must be destroyed before their context and are not safe for
  concurrent use.

## Python: `aginfer.dev.CommandExecutor`

The executor runs one executable plan command by command with the plan layout:
one weights region, one arena, one state region and one workspace at the
planned offsets, plus one buffer per port. Storage is resolved with the session's
rules (region bases, alias roots, ports bound to their root value, no writes to
weights or inputs). Device memory comes from the CUDA runtime through ctypes;
torch is not required, and importing the module does not import it.

```python
from aginfer.compiler.pipeline import build_source
from aginfer.dev import CommandExecutor

with build_source(checkpoint, **compile_options) as build:      # no AIM is written
    with CommandExecutor.from_build(build) as executor:
        executor.write("image_0", image0)                        # ... every input port
        executor.run()                                           # command by command
        action = executor.read("infer.action")
        executor.capture(); executor.run()                       # optional: one graph
```

`CommandExecutor.from_aim(path)` executes the variant an AIM holds for the
current device instead. `compile_source` is `build_source` followed by the AIM
write, so both paths consume the same lowering, plan and packed weights.

## Equivalence (L3)

With the plan layout and the same fixed algorithms, the dynamic result must equal
the deployment session bit for bit. `dev_executor_test` checks this on the
synthetic graph AIM (eager and captured replay, plus a module-identity refusal).
The full PI0.5 SM89 baseline was also checked locally: the in-process plan is
byte-identical to the AIM's, and E0/E1 actions are bit-identical in eager and
graph replay. Prototype commands and the per-value layout are not implemented.
