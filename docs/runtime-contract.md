# Experimental runtime contract

AgInfer's deployment boundary is the C API in `include/aginfer/c_api.h`.
`include/aginfer/runtime.hpp` is a header-only C++17 RAII wrapper over the same
functions; it is not a separate C++ ABI. Both the artifact format and runtime
ABI remain experimental; numerical model validation alone does not freeze a
public release ABI.

## Versions and fail-closed rules

- `AI_RUNTIME_ABI_VERSION` identifies the callable C ABI. An AIM with another
  runtime ABI is rejected at load time.
- Every extensible C input/output struct starts with `struct_size` and
  `struct_version`. Call its `*_init` function before use. A short struct, an
  unknown version, non-zero unknown flags, or an invalid enum is rejected.
- Experimental AIM v2, compatibility-table v1, and execution-plan v1/v2 have
  independent fixed headers. Unknown major versions, newer minor versions,
  non-zero reserved bytes, oversized counts, and out-of-bounds tables fail
  closed. Prototype AIM v1 files are intentionally incompatible.
- Target selection is exact. The host platform and CUDA architecture must have
  an explicit variant; there is no cross-architecture fallback or PTX JIT.
- V2 plans may have zero input ports for constant-only offline evaluation, but
  still require at least one output port and complete binding of external storage.
- CUDA Driver/Runtime and provider ABI requirements live in the checksummed
  binary compatibility section. The human-readable manifest is not consulted
  for runtime compatibility decisions.

The AIM header's file checksum (also exposed as `AimInfo.file_sha256`) hashes
the file with its own 32-byte checksum field at offset 152 zeroed. It is not
the raw-file SHA-256 produced by `sha256sum`; validation reports should label
these two identities separately.

### Load-time checksum policy

Full AIM container checksum scans are enabled automatically for CMake `Debug`
builds. Other configurations (including `Release` and `RelWithDebInfo`) skip
these scans by default. To build a verification runtime in any configuration,
set `-DAGINFER_VERIFY_AIM_CHECKSUMS=ON`; setting it `OFF` does not disable the
automatic checks in `Debug`. This is a compile-time policy, not an enqueue or
session option.

Fast loading still checks section bounds, header versions/reserved fields,
compatibility records, variant bounds and exact CUBIN architecture. It does not
detect arbitrary weight/content corruption that preserves those structures.
Use the offline `aginfer verify` command on artifacts before deployment; its
full checksum verification is independent of the C++ build configuration.
Neither path authenticates an untrusted artifact or permits modifying a mapped
AIM while it is in use.

This policy applies to container checksums in `ai_model_load`. Small binary
plan/command integrity checks at session creation and module identity checks at
prepare remain enabled; fast loading does not remove those execution contracts.

## Ownership and lifetime

`ai_runtime_create`, `ai_model_load`, and `ai_session_create` return opaque,
caller-owned handles. Destroy them with the matching function. Destroying a
null handle is allowed. A runtime and model must outlive every session created
from them, and a session must be externally synchronized rather than used
concurrently.

Strings returned through `ai_port_info.diagnostic_name` remain valid while the
model and session remain alive. Tensor storage is always caller-owned: binding
copies the pointer and validates the static contract but does not retain a C
object or copy the buffer. The pointer must remain valid through every enqueue
that uses the binding.

## Execution phases

1. `ai_model_load` mmaps and validates the container structure, binary
   compatibility table, variants, and exact CUBIN architecture. Debug and
   verification builds additionally check all container checksums. It does not
   create a CUDA context or upload weights.
2. `ai_session_create` selects one exact target/profile, validates provider
   compatibility, and parses the bounded binary execution plan.
3. Bind inputs and outputs by compile-time numeric port ID. Names are for
   inspection and diagnostics only. Execution-plan v2 requires all ports bound
   before prepare; their addresses then stay fixed for the session lifetime.
   Updating buffer contents does not require rebinding.
4. `ai_session_prepare` loads the CUBIN, uploads weights, allocates fixed
   arena/state/workspace, resolves functions, and reconstructs fixed library
   descriptors and algorithms. V2 library commands are recorded on a temporary
   nonblocking capture stream to trigger deferred library initialization. The
   resulting graph is destroyed without instantiation or launch: no caller
   input is read, no caller output is written, and execution counters remain
   zero. No tactic search is performed. A failed prepare leaves the session
   unusable; recreate it rather than retrying a partial initialization.
5. `ai_session_enqueue` requires a prepared session and all selected-profile
   ports to be bound. It launches on the caller-provided CUDA stream without an
   implicit device synchronization.

Execution-plan v1 launches fixed CUDA kernels directly. V2 dispatches a bounded
tagged command stream through prepared native providers; enqueue itself does
not parse plans, load modules, allocate device memory, choose algorithms, or
synchronize. Vendor libraries can still perform cached kernel-handle queries;
these are not a promise of lookup-free third-party internals. Prepare-time
capture preflight alone is not a deployment CUDA Graph replay mode.

### Default full-model CUDA Graph replay (v2)

Public v2 sessions always use full-model CUDA Graph replay. Pass `nullptr` options
or use `ai_session_options_init`; no graph option is needed. Session `flags` are
reserved and must be zero. The experimental `AI_SESSION_CUDA_GRAPH` opt-in flag
has been removed: callers of that short-lived API must remove the flag assignment
and rebuild. Nonzero flags fail explicitly rather than silently changing mode.
Legacy execution-plan v1 still uses its original direct-kernel path.
The v2 direct-submission path is retained only as an internal diagnostic facility.
No AIM rewrite, numerical algorithm change, or runtime tactic search is involved.
After normal library preflight, Prepare records **all** commands, instantiates
the resulting graph and uploads it on a private nonblocking stream. It waits
for that upload, but never launches the model: inputs are not consumed, outputs
are untouched, and submission counters remain zero. State refresh commands are
inside the graph and execute on every replay. Prepare is idempotent after success.

Enqueue submits one `cudaGraphLaunch` on the caller stream. It does not loop over
commands even for accounting: logical provider counts are derived when queried.
`ai_session_get_execution_info` includes logical commands submitted via graph
launches. `ai_session_get_cuda_graph_info` separately reports whether graph mode
is enabled, whether instantiation succeeded, captured node count, and successful
launch submissions. These are host-side receipts, not GPU completion or numerical
validation. Capture, instantiation or launch failure is returned, never silently
replaced by direct execution. The artifact's offline `capture_safe`/validation
records are not upgraded by this runtime capture attempt.

Graph replay does not replace or prevent offline constant folding, fusion, layout
planning, precision validation, or tactic selection. A changed plan/new session
gets a new graph. Future providers must support capture without host-side
input-dependent work. All optimization comparisons must use matching graph
policies: launch-overhead reductions cannot be counted twice. The startup and
fixed-address constraints below still apply; capture failures are errors, not an
automatic performance fallback.

IO addresses stay frozen; update the contents at those addresses for new requests.
The caller must order IO writes and inference on streams correctly and wait for
outstanding GPU work before destroying sessions or buffers. A session is not
concurrently reusable; separate sessions own separate graphs/state/workspaces.
For example, an input upload on the default stream is not automatically ordered
before a graph on a nonblocking stream. Use the same stream for async upload and
enqueue, establish an event dependency, or finish the upload explicitly first;
pageable-host `cudaMemcpy` returning is not a substitute for that ordering.
Internal graph mode rejects enqueue into an externally capturing stream, so an
outer recording cannot be mistaken for an executed internal graph submission.
Graph resources are destroyed before their commands, memory and CUBIN module.

CUDA graph handles/executables are process/context-bound, not a portable AIM blob.
A future explicit-node plan could persist node dependencies, stable kernel IDs,
launch arguments and relocatable buffer offsets, then rebuild/instantiate nodes
without stream capture. This is not the same as serializing a captured graph:
vendor-library internal function handles and arguments need a supported ownership
and relocation contract. The current implementation captures once per prepared
session, not once per inference. See the [CUDA Graph API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html).

## Shared library and Python binding

The CMake target `aginfer` (option `AGINFER_BUILD_SHARED_RUNTIME`, default ON,
CMake ≥ 3.24) builds `libaginfer.so` from the same archive that static C++
consumers link. A linker version script exports only `ai_*` symbols; it adds
no entry points and has no Python dependency.

`aginfer.runtime` is a ctypes binding over that library. It is the same
Load → Bind → Prepare → Enqueue path, not a second implementation:

```python
from aginfer.runtime import Runtime
session = Runtime().load("model.aim").session()
io = session.allocate_io()          # torch tensors bound to every port
session.prepare()
io["x"].copy_(x)
session.enqueue(torch.cuda.current_stream())
```

- The library is found from the `library` argument, then `AGINFER_LIBRARY`,
  then the dynamic loader path.
- Importing the module does not import torch. `allocate_io` and `bind`
  (tensor checks) need torch; `bind_pointer(port, address, byte_size)` does
  not.
- Execution-plan v2 carries no port names, so `ai_port_info.diagnostic_name`
  is empty. The binding names ports from the AIM graph section (entry inputs,
  then outputs, in port-id order). Binding itself always uses port ids.
- Errors are raised as `RuntimeStatusError` with the `ai_status` name and the
  session or thread error text.
- Ownership follows the C contract: the session keeps its model and runtime
  alive and holds a reference to every bound tensor until `close`.

`aginfer_run` is the reference C++ runner for the same ABI: raw input files in
(`--in PORT=FILE`, PORT a port id or diagnostic name), raw output files out,
and one JSON receipt line with command, fallback and graph counters. The
`python_runtime_binding_test` CTest compares the binding with this runner byte
for byte on a synthetic graph AIM.
