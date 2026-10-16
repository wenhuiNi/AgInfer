"""Explicit row packing + one fixed cuBLASLt GEMM + output unpacking."""
from dataclasses import dataclass
import struct
from ..errors import FormatError, ValidationError
from ..schema import AOT_ARCHES, CudaArch
from .cublaslt import CublasLtLinearPayload, CublasLtDType

HEADER = struct.Struct('<8sHHIQQ32s')
MAGIC = b'AIBLM1\0\0'


def aligned(n):
    return (n + 255) // 256 * 256


@dataclass(frozen=True)
class PackedLinearPayload:
    batch: int
    linear: CublasLtLinearPayload
    direct_io: bool = False

    def __post_init__(self):
        if (type(self.direct_io) is not bool or type(self.batch) is not int or not 2 <= self.batch <= 8
                or not isinstance(self.linear, CublasLtLinearPayload)):
            raise ValidationError('packed linear requires 2..8 inputs and a fixed linear payload')
        p = self.linear.problem
        if (p.target_arch not in AOT_ARCHES or p.m % self.batch or not 1 <= p.m // self.batch <= 2048
                or p.m > 8192 or max(p.n, p.k) > 32768
                or max(self.linear.alignments) > 256 or self.linear.workspace_bytes > 64 * 1024**2
                or self.gemm_offset > 256 * 1024**2):
            raise ValidationError('packed linear exceeds the delivered extent/alignment/workspace envelope')
        if self.direct_io and (self.input_bytes % 256 or self.output_bytes % 256):
            raise ValidationError('direct packed slices must preserve 256-byte alignment')

    @property
    def problem(self): return self.linear.problem
    @property
    def scalar(self): return 4 if self.problem.dtype == CublasLtDType.F32 else 2
    @property
    def input_bytes(self): return self.problem.m // self.batch * self.problem.k * self.scalar
    @property
    def output_bytes(self): return self.problem.m // self.batch * self.problem.n * self.scalar
    @property
    def output_offset(self): return aligned(self.batch * self.input_bytes)
    @property
    def gemm_offset(self): return self.output_offset + aligned(self.batch * self.output_bytes)
    @property
    def workspace_bytes(self): return (0 if self.direct_io else self.gemm_offset) + self.linear.workspace_bytes

    def to_bytes(self):
        return HEADER.pack(MAGIC, 1, int(self.direct_io), self.batch, self.problem.m // self.batch,
                           self.workspace_bytes, bytes(32)) + self.linear.to_bytes()

    @classmethod
    def from_bytes(cls, data):
        try:
            if len(data) != 256: raise ValueError('size')
            h = HEADER.unpack(bytes(data[:64]))
            if h[2] not in (0, 1): raise ValueError('minor version')
            result = cls(h[3], CublasLtLinearPayload.from_bytes(data[64:]), bool(h[2]))
            if result.to_bytes() != bytes(data): raise ValueError('noncanonical')
            return result
        except (ValueError, TypeError, ValidationError) as e:
            raise FormatError('invalid packed linear payload') from e
