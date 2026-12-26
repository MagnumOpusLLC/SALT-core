"""Embed Metal source, borrowing the same pinned arithmetic as the other Salt backends."""
from pathlib import Path
from hashlib import sha256
import ast
import os
import sys

root = Path(__file__).resolve().parents[2]
raw = (root / 'src/gpu_metal_ops_source.h').read_bytes()
if sha256(raw).hexdigest() != '7cbe4364379fd24b10e9330e6af06868e270f19dec55a89d5574f8f833556960':
    raise ValueError('Requalify the shared Metal arithmetic before changing this pin')
lines = [ast.literal_eval(s.strip().rstrip(';')) for s in raw.decode().splitlines()
         if s.strip().startswith('"')]
math = ''.join(lines)
math = math[math.index('struct DD'):math.index('inline float gelu')]
for name in ('inline float load_bf16_le', 'inline float text_weight', 'struct TextRowsArgs',
             'kernel void text_rmsnorm_ledger_rows', 'kernel void text_residual_ledger_rows'):
    line, = [s for s in lines if s.startswith(name)]
    math += line

# No compiler SDK or offline metallib; C99 does not require long string literals.
panel = (root / 'src/fractional_panel.metal').read_text()
if os.environ.get('GLIMMER_METAL_K_UNROLL') == '32':
    # Unroll the 32 eight-column steps within each group, never the ordered
    # outer correction fold. Both register widths use this single template.
    loop = '#pragma clang loop unroll_count(4)\n        for(uint k=0;k<256;k+=8)'
    if panel.count(loop) != 1:
        raise ValueError('Unrecognized fractional register-panel K loop')
    panel = panel.replace(loop, loop.replace('count(4)', 'count(32)'))
code = panel + '\n' + math
if os.environ.get('GLIMMER_METAL_FILE_KEEP') in ('1', 'resident'):
    # Specialize only pointer arguments of the existing target kernels. One
    # matrix can span three independent source ranges (including two files).
    raw_scalar = (root / 'src/fractional_metal.inc').read_text().split('#else', 1)[0]
    scalar = ''.join(ast.literal_eval(s) for s in raw_scalar.splitlines() if s.startswith('"'))
    panel = (root / 'src/fractional_panel.metal').read_text()
    views = scalar[scalar.index('template<uint Rows>'):] + panel[panel.index('template<int R, int T>'):]
    for src, dst, count in (
        ('kernel void project', 'kernel void file_project', 4),
        ('fractional', 'file_fractional', 3), ('reg_panel', 'file_reg_panel', 3),
        ('[[buffer(2)]],', '[[buffer(2)]], device const uchar *sc [[buffer(3)]], device const uchar *bi [[buffer(4)]],', 4),
        ('constant Job &p,', 'device const uchar *sc, device const uchar *bi, constant Job &p,', 2),
        ('w,x,d,gid,lane', 'w,x,sc,bi,d,gid,lane', 2),
        ('bank,work,p,block', 'bank,work,sc,bi,p,block', 2),
        ('w+p.scales', 'sc+p.scales', 2), ('w+p.biases', 'bi+p.biases', 2),
    ):
        if views.count(src) != count:
            raise ValueError('Unrecognized file-view binding: ' + src)
        views = views.replace(src, dst)
    code += '\n' + views
stripes = os.environ.get('GLIMMER_METAL_BF_STRIPES', '1')
if stripes != '1':
    if stripes != '4' or sys.argv[2:] != ['bf16-split']:
        raise ValueError('GLIMMER_METAL_BF_STRIPES=4 requires bf16-split')
    code += '\n#define GL_BF_STRIPES4 1\n'
    if os.environ.get('GLIMMER_METAL_BF_ROWS') == '1':
        code += '#define GL_METAL_BF_ROWS 1\n'
if sys.argv[2:] == ['bf16-split']:
    width, = [line for line in Path(__file__).with_name('glimmer.h').read_text().splitlines()
              if line.startswith('#define GL_BF_PART ')]
    context = os.environ.get('GLIMMER_METAL_CONTEXT', '4096')
    if context not in ('4096', '8192'):
        raise ValueError('invalid Metal split context')
    code += '\n' + width + f'\n#define GL_BF_PARTS ({context}/GL_BF_PART)\n'
    if os.environ.get('GLIMMER_METAL_GLOBAL_LINEAR') == '1':
        if stripes != '4':
            raise ValueError('Linear global PREFILL requires four stripes')
        code += '#define GL_METAL_GLOBAL_LINEAR 1\n'
    if os.environ.get('GLIMMER_METAL_LOCAL_DIRECT') == '1':
        if os.environ.get('GLIMMER_METAL_GLOBAL_LINEAR') != '1':
            raise ValueError('Local direct PREFILL requires the global linear profile')
        code += '#define GL_METAL_LOCAL_DIRECT 1\n'
    if os.environ.get('GLIMMER_METAL_RING_PREFILL') == '1':
        if (os.environ.get('GLIMMER_METAL_LOCAL_DIRECT') != '1' or
                os.environ.get('GLIMMER_METAL_PACKED_DECODE') != '1' or
                os.environ.get('GLIMMER_METAL_LOCAL_REUSE', '0') != '0'):
            raise ValueError('Ring PREFILL requires direct local and packed decode, without expanded reuse')
        code += '#define GL_METAL_RING_PREFILL 1\n'
    if os.environ.get('GLIMMER_METAL_ACTIVE_SPLITS') == '1':
        code += '#define GL_METAL_ACTIVE_SPLITS 1\n'
    if os.environ.get('GLIMMER_METAL_MERGE_SCALARS') == '1':
        code += '#define GL_METAL_MERGE_SCALARS 1\n'
    packed = os.environ.get('GLIMMER_METAL_PACKED_DECODE')
    if packed in ('1', 'shared'):
        code += '#define GL_METAL_PACKED_DECODE 1\n'
        tile = os.environ.get('GLIMMER_METAL_KV_TILE', '0')
        if tile != '0':
            if packed != '1' or stripes != '4' or tile not in ('2', '4', '8', '2r'):
                raise ValueError('invalid linear target KV tile')
            code += f'#define GL_METAL_KV_TILE {tile[0]}\n'
            if tile == '2r':
                code += '#define GL_METAL_KV_REG 1\n'
        if packed == 'shared':
            code += '#define GL_METAL_PACKED_SHARED 1\n'
if os.environ.get('GLIMMER_METAL_SPLIT_EXP') == '1':
    if sys.argv[2:] != ['bf16-split'] or stripes != '4':
        raise ValueError('Metal split exp requires four-stripe BF16 split')
    # Replace only the range reduction in the pinned source. Keep the
    # exceptional exits, staged polynomial and final ldexp verbatim.
    exp, = [line for line in lines if line.startswith('inline float salt_exp(')]
    reduction = exp[exp.index('float e[16]'):exp.index('float p=')]
    code += '\n#define GL_METAL_SPLIT_EXP 1\n'
    code += Path(__file__).with_name('attention_exp.metal').read_text()
    code += exp.replace('float salt_exp(', 'float gl_split_exp(').replace(
        reduction, 'int n;float r=gl_reduce_exp(x,n);')
if sys.argv[2:] in (['bf16-c99'], ['bf16-split']):
    code += '\n#define GL_BF16_C99 1\n' + Path(__file__).with_name('attention_block.h').read_text()
code += Path(__file__).with_name('execution.metal').read_text()
if os.environ.get('GLIMMER_METAL_TOP16') == '1':
    code += '\n' + Path(__file__).with_name('shortlist.metal').read_text()
if os.environ.get('GLIMMER_METAL_FFN_SG2') == '1':
    code += '\n' + Path(__file__).with_name('ffn_sg2.metal').read_text()
with Path(sys.argv[1]).open('w') as out:
    out.write('static const unsigned char graph_source[] = {\n')
    data = code.encode()
    for i in range(0, len(data), 32):
        out.write(','.join(map(str, data[i:i+32])) + ',\n')
    out.write('0};\n')
