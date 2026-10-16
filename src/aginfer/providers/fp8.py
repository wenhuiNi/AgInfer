"""Experimental compiled-library provider ABI, not a model precision policy."""
from dataclasses import dataclass
import struct
from ..errors import FormatError, ValidationError
from ..schema import CudaArch

PAYLOAD = struct.Struct('<8sHHIIIIIQ88s')
assert PAYLOAD.size == 128


@dataclass(frozen=True)
class Fp8Payload:
    kind: int  # 1: GEMM, 2: BF16 quantize, 3: packed GELU-mul quantize
    m: int
    n: int
    k: int

    def __post_init__(self):
        if (any(type(v) is not int for v in (self.kind, self.m, self.n, self.k)) or
            self.kind not in (1, 2, 3) or not 1 <= self.m <= 2048 or
            not 128 <= self.k <= 32768 or self.k % 128 or
            (not 128 <= self.n <= 32768 or self.n % 128 if self.kind == 1 else self.n != 0)):
            raise ValidationError('invalid block128 FP8 payload shape/form')

    @property
    def target_arch(self): return CudaArch.SM120

    @property
    def workspace_bytes(self): return 0

    def to_bytes(self):
        return PAYLOAD.pack(b'AIF8B1\0\0', 1, 0, 120, self.kind, self.m, self.n, self.k, 0, bytes(88))

    @classmethod
    def from_bytes(cls, data):
        if len(data) != PAYLOAD.size:
            raise FormatError('invalid FP8 payload length')
        magic, major, minor, arch, kind, m, n, k, scratch, reserved = PAYLOAD.unpack(data)
        if (magic, major, minor, arch, scratch, reserved) != (b'AIF8B1\0\0', 1, 0, 120, 0, bytes(88)):
            raise FormatError('invalid FP8 payload ABI/reserved fields')
        return cls(kind, m, n, k)


@dataclass(frozen=True)
class Fp8Lowering:
    commands: tuple
    capabilities: tuple


def lower_fp8(schedule, *, target_arch):
    """Lower only explicit scale-aware IR, never choose model precision here.

    Constants stay in the existing ConstantStore/packed-weights machinery.
    Unsupported targets are refused, not replaced by a higher-precision op.
    """
    import hashlib
    from ..ir import DType, Device, Layout, Op, TensorType, Value
    from ..ir.fp8 import verify_fp8_op
    from ..lowering.assemble import CommandPlacement
    from ..lowering.capability import ProviderCapability
    from ..lowering.command import CommandOperand, CommandTag, OperandAccess, ProviderCommand
    from ..lowering.inventory import LoweringKind
    from ..lowering.schedule import ExecutionSchedule
    if not isinstance(schedule, ExecutionSchedule):
        raise ValidationError('FP8 lowering requires a schedule')
    # Block128 FP8 runs only on sm_120a; programs without FP8 ops lower anywhere.
    if target_arch != CudaArch.SM120 and any(
            op.opcode in ('fp8_block_quantize', 'fp8_block_gemm') for op in schedule.ops):
        raise ValidationError('FP8 lowering requires exact SM120')
    commands, capabilities = [], {}
    for op in schedule.ops:
        if op.opcode not in ('fp8_block_quantize', 'fp8_block_gemm'):
            continue
        ins=tuple(schedule.values[v].type for v in op.inputs)
        outs=tuple(schedule.values[v].type for v in op.outputs)
        def tensor(t): return TensorType(DType(t.dtype), t.shape, Layout(t.layout), Device(t.device))
        # Validate the actual schedule, not only the source program that once produced it.
        verify_fp8_op(Op(op.opcode,tuple(f'v{v}' for v in op.inputs),
            tuple(Value(f'v{v}',tensor(t)) for v,t in zip(op.outputs,outs)),op.attributes),
            tuple(tensor(t) for t in ins),'FP8 lowering')
        gemm=op.opcode=='fp8_block_gemm'
        m,k=ins[0].shape if gemm else outs[0].shape
        kind=1 if gemm else (2 if dict(op.attributes)['producer']=='bf16' else 3)
        p=Fp8Payload(kind,m,ins[1].shape[0] if gemm else 0,k)
        payload=p.to_bytes()
        cap=ProviderCapability(6,1,0,'aginfer-fp8-block128=1',f'aginfer.fp8.block128.form{kind}.v1',
            hashlib.sha256(payload).hexdigest(),target_arch,
            LoweringKind.GEMM if gemm else LoweringKind.AOT_CUDA,op.opcode,ins,outs,
            op.attributes,True,0)
        capabilities[cap.digest]=cap
        command=ProviderCommand(CommandTag.CUDA_KERNEL,6,1,0,cap.digest,
            tuple(CommandOperand(v,OperandAccess.READ) for v in op.inputs)+
            tuple(CommandOperand(v,OperandAccess.WRITE) for v in op.outputs),payload,capture_safe=True)
        commands.append(CommandPlacement(op.execution_index,(op.execution_index,),command))
    return Fp8Lowering(tuple(commands),tuple(capabilities.values()))
