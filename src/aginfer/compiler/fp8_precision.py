"""Explicit offline block128 candidates, never an automatic precision policy."""
from dataclasses import replace
import hashlib
import math

from .identity import digest
from .projection_fusion import DerivedTensor
from ..errors import ValidationError
from ..ir import DType, Device, Op, Region, Value, attributes, dump_program, verify_program

NAMESPACE = 'aginfer_fp8_block128'
POLICY = 'aginfer.fp8-linear-recipe.v1'


def quantize_weight_block(data, k):
    """128 BF16 rows -> E4M3FN RNE + FP32 dequantization scales.

    Offline NumPy only; max over each 128x128 weight block, not activation
    calibration. Nonfinite checkpoint values are refused before publication.
    """
    import numpy as np
    if len(data) != 128 * k * 2 or k % 128 or not 128 <= k <= 32768:
        raise ValidationError('invalid FP8 weight block extent')
    values = (np.frombuffer(data, dtype='<u2').astype(np.uint32) << 16).view(np.float32).reshape(128, k)
    if not np.isfinite(values).all():
        raise ValidationError('FP8 weights must be finite')
    amax = np.abs(values.reshape(128, k // 128, 128)).max(axis=(0, 2))
    scale = np.where(amax == 0, np.float32(1),
                     np.maximum(amax / np.float32(448), np.finfo(np.float32).tiny)).astype('<f4')
    scaled = values / np.repeat(scale, 128)[None, :]
    codes = np.arange(127, dtype=np.int32)
    exponent, mantissa = codes >> 3, codes & 7
    lut = np.where(exponent == 0, mantissa * 2.**-9,
                   (1 + mantissa / 8) * 2.**(exponent - 7)).astype(np.float32)
    positive = np.abs(scaled)
    hi = np.minimum(np.searchsorted(lut, positive), 126)
    lo = np.maximum(hi - 1, 0)
    dhi, dlo = lut[hi] - positive, positive - lut[lo]
    nearest = np.where((dhi < dlo) | ((dhi == dlo) & (hi % 2 == 0)), hi, lo)
    encoded = nearest.astype(np.uint8) | (np.signbit(scaled).astype(np.uint8) << 7)
    return encoded.tobytes(), scale.tobytes()


class Fp8ConstantView:
    """Bounded streaming offline conversion with shared derived identities."""
    def __init__(self, source, specs):
        self.source, self.specs = source, specs

    def tensor(self, namespace, name):
        if namespace != NAMESPACE:
            return self.source.tensor(namespace, name)
        spec = self.specs.get(name)
        if spec is None or digest(spec) != name:
            raise ValidationError('FP8 constant identity mismatch')
        n, k = spec['source_shape']
        shape = (n, k) if spec['kind'] == 'weight' else (n // 128, k // 128)
        dtype = 'F8_E4M3' if spec['kind'] == 'weight' else 'F32'
        return DerivedTensor(dtype, shape, math.prod(shape) * (1 if dtype == 'F8_E4M3' else 4))

    def iter_chunks(self, namespace, name, *, chunk_size):
        if namespace != NAMESPACE:
            yield from self.source.iter_chunks(namespace, name, chunk_size=chunk_size)
            return
        self.tensor(namespace, name)
        spec = self.specs[name]
        n, k = spec['source_shape']
        ns, key = spec['source_namespace'], spec['source_name']
        tensor = self.source.tensor(ns, key)
        if tensor.dtype != 'BF16' or tuple(tensor.shape) != (n, k) or tensor.byte_length != n * k * 2:
            raise ValidationError('FP8 source weight changed')
        block_bytes, pending, total = 128 * k * 2, bytearray(), 0
        for chunk in self.source.iter_chunks(ns, key, chunk_size=128 * k * 2):
            pending.extend(chunk)
            while len(pending) >= block_bytes:
                w, s = quantize_weight_block(bytes(pending[:block_bytes]), k)
                del pending[:block_bytes]
                total += block_bytes
                output = w if spec['kind'] == 'weight' else s
                for offset in range(0, len(output), chunk_size):
                    yield output[offset:offset + chunk_size]
        if pending or total != n * k * 2:
            raise ValidationError('FP8 source weight stream is short or oversized')


def apply_fp8_recipe(program, constants, recipe):
    """Select exact function/output sites in a digest-bound post-fusion IR.

    Only CUDA row-major BF16 linears with immutable weights and positive-zero
    bias qualify. Preserve all public shapes and insert explicit scale operands.
    Unsupported or stale requests fail, never silently keep a requested site.
    """
    verify_program(program)
    try:
        import numpy as np
    except ImportError as exc:
        raise ValidationError('offline FP8 quantization requires the quantization extra (NumPy)') from exc
    program_sha = hashlib.sha256(dump_program(program).encode()).hexdigest()
    if (not isinstance(recipe, dict) or set(recipe) != {'schema', 'program_sha256', 'sites'}
            or recipe['schema'] != POLICY or recipe['program_sha256'] != program_sha
            or not isinstance(recipe['sites'], list) or not recipe['sites']):
        raise ValidationError('FP8 recipe must select sites in the exact post-fusion program')
    requested = set()
    for site in recipe['sites']:
        if (not isinstance(site, dict) or set(site) != {'function', 'output'}
                or any(not isinstance(v, str) or not v for v in site.values())):
            raise ValidationError('invalid FP8 recipe site')
        key = (site['function'], site['output'])
        if key in requested:
            raise ValidationError('duplicate FP8 recipe site')
        requested.add(key)
    specs, found, functions, sites = {}, set(), [], []
    for function in program.functions:
        ops = function.body.ops
        producers = {v.value_id: op for op in ops for v in op.outputs}
        types = {v.value_id: v.type for v in function.inputs}
        types.update({v.value_id: v.type for op in ops for v in op.outputs})
        if any(op.opcode == 'constant_ref' and op.attribute('namespace') == NAMESPACE for op in ops):
            raise ValidationError('FP8 recipe must run once')
        names = set(types)

        def fresh(base, tensor):
            name, index = base + '.fp8', 0
            while name in names:
                index += 1; name = base + f'.fp8.{index}'
            names.add(name)
            return Value(name, tensor)

        def zero(name):
            op = producers.get(name)
            if op is None:
                return False
            if op.opcode == 'constant':
                return all(v == 0 and math.copysign(1, v) > 0 for v in op.attribute('value'))
            if op.opcode in ('reshape', 'broadcast_in_dim'):
                return zero(op.inputs[0])
            if op.opcode == 'constant_ref':
                expected, count, positive_zero = math.prod(types[name].shape) * 2, 0, True
                for chunk in constants.iter_chunks(op.attribute('namespace'), op.attribute('name'), chunk_size=65536):
                    count += len(chunk); positive_zero &= not any(chunk)
                return count == expected and positive_zero
            return False

        output_ops = []
        for op in ops:
            key = (function.name, op.outputs[0].value_id) if len(op.outputs) == 1 else None
            if key not in requested:
                output_ops.append(op); continue
            if op.opcode != 'linear' or len(op.inputs) != 3:
                raise ValidationError('FP8 site must be a linear operation')
            x, w, b = (types[v] for v in op.inputs)
            y = op.outputs[0]
            weight = producers.get(op.inputs[1])
            if (any(t.dtype != DType.BF16 or t.device != Device.CUDA or t.layout != 'row_major'
                    or any(type(d) is not int for d in t.shape) for t in (x, w, b, y.type))
                    or x.rank < 2 or w.rank != 2 or not 1 <= math.prod(x.shape[:-1]) <= 2048
                    or any(d % 128 or not 128 <= d <= 32768 for d in w.shape)
                    or weight is None or weight.opcode != 'constant_ref' or not zero(op.inputs[2])):
                raise ValidationError('FP8 linear requires eligible BF16 shape, constant weight and zero bias')
            m, k, n = math.prod(x.shape[:-1]), x.shape[-1], w.shape[0]
            base = dict(source_namespace=weight.attribute('namespace'), source_name=weight.attribute('name'),
                        source_shape=list(w.shape), policy='bf16-block128-amax-rne-e4m3fn.v1')
            xv = fresh(op.inputs[0], replace(x, shape=(m, k)))
            q = fresh(xv.value_id, replace(xv.type, dtype=DType.F8_E4M3))
            sa = fresh(q.value_id, replace(xv.type, dtype=DType.F32, shape=(m, k // 128)))
            weights = []
            for kind, dtype, shape in (('weight', DType.F8_E4M3, (n, k)),
                                       ('scale', DType.F32, (n // 128, k // 128))):
                spec = dict(base, kind=kind); name = digest(spec); specs[name] = spec
                value = fresh(y.value_id + '.' + kind, replace(w, dtype=dtype, shape=shape))
                output_ops.append(Op('constant_ref', (), (value,), attributes(namespace=NAMESPACE, name=name)))
                weights.append(value.value_id)
            result = fresh(y.value_id, replace(y.type, shape=(m, n)))
            output_ops.extend((Op('reshape', (op.inputs[0],), (xv,), attributes(shape=(m, k))),
                Op('fp8_block_quantize', (xv.value_id,), (q, sa), attributes(producer='bf16')),
                Op('fp8_block_gemm', (q.value_id, weights[0], sa.value_id, weights[1]), (result,)),
                Op('reshape', (result.value_id,), (y,), attributes(shape=y.type.shape))))
            found.add(key)
            sites.append(dict(function=function.name, output=y.value_id, m=m, n=n, k=k))
        functions.append(replace(function, body=Region(tuple(output_ops))))
    if found != requested:
        raise ValidationError('FP8 recipe contains missing sites')
    result = replace(program, functions=tuple(functions))
    verify_program(result)
    report = dict(policy=POLICY, recipe=recipe, static_sites=sites, constants=specs,
                  numerical_validation='not_run', numpy_version=np.__version__)
    return result, Fp8ConstantView(constants, specs), report
