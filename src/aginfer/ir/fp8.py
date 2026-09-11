"""Explicit block128 numeric forms; no model identity or implicit FP8 casts."""
from ..errors import ValidationError
from .model import DType, Device, Layout


def verify_fp8_op(op, inputs, label):
    def require(condition):
        if not condition:
            raise ValidationError(f"{label}: invalid block128 FP8 tensor/scale contract")
    outputs = tuple(v.type for v in op.outputs)
    require(all(t.device == Device.CUDA and t.layout == Layout.ROW_MAJOR and
                t.rank == 2 and all(type(d) is int and d > 0 for d in t.shape)
                for t in (*inputs, *outputs)))
    if op.opcode == 'fp8_block_gemm':
        require(len(inputs) == 4 and len(outputs) == 1 and not op.attributes)
        a, w, sa, sw = inputs
        m, k = a.shape
        n, wk = w.shape
        require(1 <= m <= 2048 and 128 <= n <= 32768 and 128 <= k <= 32768
                and n % 128 == k % 128 == 0 and wk == k)
        require(a.dtype == w.dtype == DType.F8_E4M3 and
                sa.dtype == sw.dtype == DType.F32 and outputs[0].dtype == DType.BF16)
        require(sa.shape == (m, k // 128) and sw.shape == (n // 128, k // 128)
                and outputs[0].shape == (m, n))
    else:
        require(len(inputs) == 1 and len(outputs) == 2 and
                op.attributes in ((('producer', 'bf16'),), (('producer', 'gelu_mul'),)))
        x = inputs[0]
        y, scale = outputs
        m, k = y.shape
        require(1 <= m <= 2048 and 128 <= k <= 32768 and k % 128 == 0)
        require(x.dtype == DType.BF16 and y.dtype == DType.F8_E4M3 and scale.dtype == DType.F32)
        require(x.shape == (m, k * (2 if op.attribute('producer') == 'gelu_mul' else 1))
                and scale.shape == (m, k // 128))
