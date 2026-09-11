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
