"""Select complete, byte-pinned CUDA operators without linking the Gemma engine."""
from hashlib import sha256
from pathlib import Path
import re
import sys

source = Path('src/gpu_cuda.cu').read_bytes() + Path('src/gpu_cuda_q4.cuh').read_bytes()


def operator(name):
    pattern = rb'^__(?:device|global)__ static \w+ ' + name.encode() + rb'\('
    hits = list(re.finditer(pattern, source, re.M))
    if len(hits) != 1:
        raise ValueError('missing or ambiguous CUDA operator: ' + name)
    start = hits[0].start()
    return source[start:source.index(b'\n}\n', start) + 3]


begin = source.index(b'#define SALT_BITMATH_EMBEDDED 1')
impl = source[begin:source.index(b'\n}\n', source.index(b'__device__ static float cuda_salt_expf(', begin)) + 3]
common = (
    'cuda_load_u16',
    'cuda_load_u32',
    'cuda_bf16',
    'cuda_q4_warp_affine',
    'cuda_q4_warp_dequant',
    'cuda_q4_warp_batch64',
)
shared = b''.join(operator(symbol) for symbol in common)
rest = b''.join(operator(symbol) for symbol in (
    'cuda_salt_rsqrtf',
    'cuda_salt_tanhf',
    'cuda_text_fail',
    'cuda_text_weight',
    'cuda_text_rmsnorm_ledger_rows',
    'cuda_text_residual_postnorm_ledger_rows',
    'cuda_text_softcap',
))
if sha256(impl + shared + rest).hexdigest() != 'add580b48c8608cd391ea9fe75227391a8c767209b73f092767b406d86e4bb5a':
    raise ValueError('requalify the shared CUDA operator source before changing this pin')
if sys.argv[2:] == ['int4']:
    # Compile the portable rounding and compact KV codec verbatim. Only the
    # target's parallel peak/sum ownership is device-specific.
    codec = Path('src/fractional.c').read_bytes()
    if sha256(codec).hexdigest() != '342d0d5ba70b529c094614a813233acf13d4f239c8c04838443c54c2593b5e3e':
        raise ValueError('requalify the fractional codec before changing this pin')
    # Only the split-attention leaf may use nearest-even for round(). The
    # pinned exp range reduction never reaches a half integer from binary32.
    # Keep the complete C99 body, including exceptional exits, verbatim. Do
    # not rebind round() in the trigonometric reduction or other operators.
    import os
    if os.environ.get('GLIMMER_CUDA_ATTENTION_RINT') == '1':
        import struct
        math = Path('src/bitmath.c').read_bytes()
        if sha256(math).hexdigest() != 'd5df0585cb5521fc92d3dad1359d4a806d18276c52ff3a58c2b8e671131e427b':
            raise ValueError('requalify attention rounding for this bitmath source')
        start = math.index(b'SALT_BITMATH_API float salt_expf(float x) {')
        exp = math[start:math.index(b'\n}\n', start) + 3]
        scale = float(exp.split(b'round((double)x * ')[1].split(b')')[0])

        # Multiplication is monotone and sign symmetric. Bracket each
        # possible tie between consecutive positive binary32 inputs. Each
        # threshold is exactly representable: strict bracketing after RN
        # also proves that the exact products are on those same sides.
        # Thus a single biased FMA cannot change the reduction index.
        def scaled(bits):
            return struct.unpack('<f', struct.pack('<I', bits))[0] * scale

        limit = 0x42b40000  # 90, above both finite cutoffs
        for i in range(int(scaled(limit))):
            lo, hi = 0, limit
            while hi - lo > 1:
                mid = (hi + lo) // 2
                if scaled(mid) < i + 0.5:
                    lo = mid
                else:
                    hi = mid
            if not scaled(lo) < i + 0.5 < scaled(hi):
                raise ValueError('attention range reduction reaches a rounding tie')
        rest += b'''#ifdef GL_ATTENTION_RINT
namespace gl_attention_exp {
__device__ __forceinline__ double round(double x) { return rint(x); }
#define SALT_BITMATH_API __device__ __forceinline__
''' + exp + b'''#undef SALT_BITMATH_API
}
#endif
'''
        if os.environ.get('GLIMMER_CUDA_ATTENTION_SCALED') == '1':
            # In [2^52,2^53), binary64 spacing is 1. A single rounded
            # multiply-add with bias 1.5*2^52 rounds to a whole unit.
            # The low 32 bits then encode that signed integer. The pinned
            # cutoffs bound n to [-126,128]; 2^128 needs two exact factors.
            term = exp.split(b'round((double)x * ')[1].split(b')')[0]
            line = b'double n = round((double)x * ' + term + b');'
            finish = b'return ldexpf(p, (int)n);'
            if exp.count(line) != 1 or exp.count(finish) != 1:
                raise ValueError('unexpected exponential source')
            body = exp.replace(b'float salt_expf(', b'float scaled_expf(').replace(
                line, b'double biased = __fma_rn((double)x, ' + term + b', 0x1.8p52);\n'
                      b'    double n = biased - 0x1.8p52;').replace(
                finish, b'int shift = __double2loint(biased);\n'
                        b'    if (shift == 128) { p = __fadd_rn(p,p); shift = 127; }\n'
                        b'    return __fmul_rn(p,__uint_as_float(unsigned(shift+127)<<23));')
            rest += (b'namespace gl_attention_exp {\n'
                     b'#define SALT_BITMATH_API __device__ __forceinline__\n' + body +
                     b'#undef SALT_BITMATH_API\n}\n')
            if os.environ.get('GLIMMER_CUDA_ATTENTION_SPLIT_REDUCTION') == '1':
                # Generate the identical Horner sequence for the global
                # split reduction. Keep activation, local and merge on their
                # existing operators. The exhaustive device test also checks
                # the reduced argument before this polynomial.
                poly = exp[exp.index(b'    float p = '):exp.index(b'    ' + finish)]
                rest += (b'namespace gl_attention_exp {\n'
                         b'__device__ __forceinline__ float polynomial(float rf) {\n'
                         + poly + b'    return p;\n}\n}\n')
    rest += b'namespace salt_codec {\n'
    rest += b'__device__ float salt_f16_to_f32(uint16_t x) { return __half2float(__ushort_as_half(x)); }\n'
    for signature in (b'uint16_t salt_fp16_rne(', b'static int quant(', b'static float step(',
                      b'int salt_fractional_store32(', b'void salt_fractional_load32('):
        start = codec.index(signature)
        rest += b'__device__ ' + codec[start:codec.index(b'\n}\n', start) + 3]
    rest += b'}\n'
    # The shared row operators call the same load helpers as the MLX family.
    shared_loads = b''.join(operator(name) for name in common[:3])
    impl = shared_loads + impl
Path(sys.argv[1]).write_bytes(impl + rest)
