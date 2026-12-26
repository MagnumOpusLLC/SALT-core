"""Authenticate original MLX or Meta INT4 shards. No converted payload."""
import math
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile

SPEC = json.loads(Path(__file__).with_name('source.json').read_bytes())
DRAFT = json.loads(Path(__file__).with_name('dflash2.json').read_bytes())
INT4, INT4_DRAFT = json.loads(Path(__file__).with_name('int4.json').read_bytes())
REVISION = SPEC['revision']
SHARDS = sorted(name for name in SPEC['files'] if name.endswith('.safetensors'))
RECEIPT = 'glimmer-mlx4.auth.json'
IMAGE_SHARD = 'model-00004-of-00004.safetensors'
IMAGE_SPEC = dict(SPEC, files={**SPEC['files'], IMAGE_SHARD: [
    3494686040, '9273e4b3b9dd099e71cdd218f31f9dcd1fef5ba8b5f2eb3dd99302ff5ddbc38a']})
H, F, Q, K, V = 6656, 19968, 4096, 256, 202048


def tensors():
    """Wire order shared with native.c. A vector has one BF16 component."""
    def matrix(name, rows, cols):
        yield name + '.weight', 'U32', [rows, cols // 8]
        yield name + '.scales', 'BF16', [rows, cols // 64]
        yield name + '.biases', 'BF16', [rows, cols // 64]

    yield from matrix('model.embed_tokens', V, H)
    for i in range(52):
        base = f'model.layers.{i}.'
        for norm in ('input', 'post_attention', 'pre_feedforward', 'post_feedforward'):
            yield base + norm + '_layernorm.weight', 'BF16', [H]
        for name, rows, cols in (('self_attn.q', Q, H), ('self_attn.k', K, H),
                                 ('self_attn.v', K, H), ('self_attn.gate', Q, H),
                                 ('self_attn.o', H, Q), ('mlp.gate', F, H),
                                 ('mlp.up', F, H), ('mlp.down', H, F)):
            yield from matrix(base + name + '_proj', rows, cols)
    yield 'model.norm.weight', 'BF16', [H]
    yield from matrix('lm_head', V, H)


def identity(fd):
    s = os.fstat(fd)
    if not stat.S_ISREG(s.st_mode):
        raise ValueError('not a regular file')
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def verify(fd, name, spec=SPEC):
    size, expected = spec['files'][name]
    digest = hashlib.sha256() if len(expected) == 64 else hashlib.sha1(f'blob {size}\0'.encode())
    offset = 0
    while offset < size:
        block = os.pread(fd, min(8 << 20, size - offset), offset)
        if not block:
            raise ValueError('short read: ' + name)
        offset += len(block)
        digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError('wrong pinned content: ' + name)


def vision_tensors():
    """BF16 in native consumption order, not shard order."""
    d, f = 1536, 8960
    tower = 'vision_tower.'
    yield tower + 'patch_embedder.patch_embedding.weight', [d, 1176]
    yield tower + 'patch_embedder.position_embedding_table.weight', [1024, d]
    def pair(name, rows=d, cols=None):
        yield tower + name + '.weight', [rows, cols] if cols else [rows]
        yield tower + name + '.bias', [rows]
    yield from pair('ln_pre')
    for i in range(50):
        prefix = f'layers.{i}.'
        yield from pair(prefix + 'norm1')
        for name in ('q_proj', 'k_proj', 'v_proj', 'proj'):
            yield from pair(prefix + 'attn.' + name, d, d)
        yield from pair(prefix + 'norm2')
        yield from pair(prefix + 'mlp.fc1', f, d)
        yield from pair(prefix + 'mlp.fc2', d, f)
    yield from pair('ln_post')
    yield 'vision_adapter.fc1.weight', [4096, 6144]
    yield 'vision_adapter.fc2.weight', [4096, 4096]
    yield 'vision_projection.weight', [H, 4096]


def packed_tensors(draft=False, vision=False):
    """Use the existing matrix order. No conversion of codes or scales."""
    for name, kind, shape in (draft_tensors() if draft else tensors()):
        if not draft and not name.startswith('lm_head.'):
            name = 'model.language_model.' + name[len('model.'):]
        if kind == 'U32':
            prefix = name[:-len('weight')]
            rows, cols = shape[0], shape[1] * 8
            if draft and prefix.endswith('.kernel_projection.'):
                yield name, 'BF16', [rows, cols]
            else:
                yield prefix + 'weight_packed', 'U8', [rows, cols // 2]
                yield prefix + 'weight_scale', 'F16', [rows, cols // 256]
                yield prefix + 'weight_offset', 'F16', [rows, cols // 256]
        elif not name.endswith(('.scales', '.biases')):
            yield name, kind, shape
    if not vision:
        return
    for name, shape in vision_tensors():
        key = 'model.' + name
        if name.startswith('vision_tower.layers.') and len(shape) == 2:
            eight = name.endswith(('.v_proj.weight', '.fc2.weight'))
            rows, cols = shape
            yield (key if eight else key + '_packed'), ('I8' if eight else 'U8'), [rows, cols if eight else cols // 2]
            yield key + '_scale', 'F16', [rows, cols // 32]
            if not eight:
                yield key + '_min', 'F16', [rows, cols // 32]
        else:
            yield key, 'BF16', shape


def check_fractional(cfg):
    q = cfg['quantization_config']
    if (q['quant_method'], q['bits'], q['format'], q['group_size']) != ('fractional_q4', 4, 'packed', 256):
        raise ValueError('unexpected fractional quantization')


def layout(files, *, vision=False, int4=False):
    cfg = json.loads(files['config.json'].read())
    text = cfg['text_config']
    if int4:
        check_fractional(cfg)
        # Meta publishes the two turn terminators in the generation config;
        # text_config.eos_token_id alone lacks the end-of-turn marker.
        generation = files['generation_config.json']
        generation.seek(0)
        eos = json.load(generation)['eos_token_id']
    else:
        eos = cfg.get('eos_token_id')
    if ((not int4 and cfg['quantization'] != {'bits': 4, 'group_size': 64, 'mode': 'affine'}) or
            model_geometry(text) != (H, F, V, 32, 2, 128, 2048, 52) or
            text['layer_types'] != (['sliding_attention'] * 3 + ['full_attention']) * 13 or
            text['layer_rope_theta'] != [500000.0, 500000.0, 500000.0, 0] * 13 or
            eos != [200001, 200008]):
        raise ValueError('unexpected Glimmer geometry or quantization')
    index = json.loads(files['model.safetensors.index.json'].read())['weight_map']
    found = {}
    prefixes = ('model.language_model.', 'lm_head.') if int4 else ('language_model.',)
    if vision:
        v = cfg['vision_config']
        if (v.get('use_ij_pos_encoding') is not True or
                cfg['image_token_id'] != 200092 or cfg['projector_hidden_size'] != 4096 or
                cfg['out_hidden_size'] != 6144 or cfg['projector_hidden_act'] != 'gelu' or
                [v[k] for k in ('hidden_size', 'intermediate_size', 'num_hidden_layers',
                                'num_attention_heads', 'patch_size', 'patch_temporal', 'merge_size',
                                'pos_emb_height', 'pos_emb_width', 'layer_norm_eps', 'hidden_act')] !=
                [1536, 8960, 50, 16, 14, 2, 2, 32, 32, 1e-5, 'gelu'] or
                v['layer_types'] != (['window_attention'] * 3 + ['full_attention']) * 12 +
                ['window_attention', 'full_attention']):
            raise ValueError('unexpected Glimmer vision geometry')
    for shard, name in enumerate(SHARDS + ([IMAGE_SHARD] if vision else [])):
        f = files[name]
        size = os.fstat(f.fileno()).st_size
        length, = struct.unpack('<Q', f.read(8))
        if not 0 < length <= 1 << 20:
            raise ValueError('invalid header length')
        start = length + 8
        header = json.loads(f.read(length))
        spans = []
        for key, item in header.items():
            if key == '__metadata__':
                continue
            lo, hi = item['data_offsets']
            if not 0 <= lo < hi <= size - start or index.get(key) != name:
                raise ValueError('invalid tensor binding: ' + key)
            spans.append((lo, hi))
            if vision or key.startswith(prefixes):
                found[key] = (shard, start + lo, hi - lo, item['dtype'], item['shape'])
        end = 0
        for lo, hi in sorted(spans):
            if lo != end:
                raise ValueError('noncontiguous tensor ranges')
            end = hi
        if end + start != size:
            raise ValueError('incomplete shard')
    if set(found) != {k for k in index if vision or k.startswith(prefixes)}:
        raise ValueError('incomplete Glimmer weights')
    result = []
    expected_tensors = [('language_model.' + k, dtype, shape) for k, dtype, shape in tensors()]
    if vision:
        expected_tensors.extend((k, 'BF16', shape) for k, shape in vision_tensors())
    if int4:
        expected_tensors = packed_tensors(vision=vision)
    for key, kind, shape in expected_tensors:
        shard, offset, length, dtype, actual = found.pop(key)
        width = {'U32': 4, 'BF16': 2, 'I8': 1, 'U8': 1, 'F16': 2}[kind]
        expected = width * shape[0] * (shape[1] if len(shape) == 2 else 1)
        if kind != dtype or shape != actual or offset % width or length != expected:
            raise ValueError('incompatible tensor: ' + key)
        result.append(f'{shard} {offset} {length}\n')
    if found or len(result) != 1463 + ((1309 if int4 else 809) if vision else 0):
        raise ValueError('unexpected tensor inventory')
    return ''.join(result).encode('ascii')


def model_geometry(cfg):
    return tuple(cfg[k] for k in ('hidden_size', 'intermediate_size', 'vocab_size',
                                  'num_attention_heads', 'num_key_value_heads',
                                  'head_dim', 'sliding_window', 'num_hidden_layers'))


def draft_tensors():
    def matrix(name, rows, cols):
        yield name + '.weight', 'U32', [rows, cols // 8]
        yield name + '.scales', 'BF16', [rows, cols // 64]
        yield name + '.biases', 'BF16', [rows, cols // 64]

    yield from matrix('fc', H, 5 * H)
    yield 'hidden_norm.weight', 'BF16', [H]
    yield 'norm.weight', 'BF16', [H]
    for i in range(5):
        prefix = f'layers.{i}.'
        for key, n in [('input_layernorm', H), ('post_attention_layernorm', H),
                       ('self_attn.q_norm', 128), ('self_attn.k_norm', 128)]:
            yield prefix + key + '.weight', 'BF16', [n]
        for key in ('attention_conv', 'mlp_conv'):
            yield prefix + key + '.base_kernel', 'BF16', [2, 2, H]
            yield from matrix(prefix + key + '.kernel_projection', H // 4, H)
        for key, r, c in (('self_attn.q', Q, H), ('self_attn.k', 1024, H),
                          ('self_attn.v', 1024, H), ('self_attn.o', H, Q),
                          ('mlp.gate', F, H), ('mlp.up', F, H), ('mlp.down', H, F)):
            yield from matrix(prefix + key + '_proj', r, c)
    yield 'candidate_selector.hidden_projection.weight', 'BF16', [256, H]
    for key in ('predecessor', 'successor'):
        yield f'candidate_selector.{key}_codebook', 'BF16', [V, 256]


def draft_layout(files, *, int4=False):
    cfg = json.loads(files['config.json'].read())
    if int4:
        check_fractional(cfg)
    if (cfg['architectures'] != ['DFlash2DraftModel'] or cfg['is_causal'] is not False or
            (not int4 and cfg['quantization'] != {'bits': 4, 'group_size': 64, 'mode': 'affine'}) or
            model_geometry(cfg) != (H, F, V, 32, 8, 128, 2048, 5) or
            cfg['num_target_layers'] != 52 or cfg['dflash_config'] != {
                'block_size': 16, 'mask_token_id': 201818, 'target_layer_ids': [1, 13, 25, 37, 49],
                'conv_kernel_size': 2, 'conv_group_size': 16, 'selector_rank': 256, 'selector_top_k': 16}):
        raise ValueError('unexpected Glimmer DFlash2 configuration')
    f = files['model.safetensors']
    n, = struct.unpack('<Q', f.read(8))
    if n != (17008 if int4 else 18977):
        raise ValueError('invalid assistant header length')
    raw = f.read(n)
    if not int4 and hashlib.sha256(raw).hexdigest() != DRAFT['header_sha256']:
        raise ValueError('invalid assistant header')
    header = json.loads(raw)
    header.pop('__metadata__', None)
    result = []
    spec = INT4_DRAFT if int4 else DRAFT
    if int4:
        index = json.loads(files['model.safetensors.index.json'].read())['weight_map']
        if index != {k: 'model.safetensors' for k in header}:
            raise ValueError('invalid INT4 assistant index')
        at = 0
        for lo, hi in sorted(v['data_offsets'] for v in header.values()):
            if lo != at or hi <= lo:
                raise ValueError('bad assistant extent')
            at = hi
        if at + 8 + n != spec['files']['model.safetensors'][0]:
            raise ValueError('incomplete assistant')
    for key, dtype, shape in (packed_tensors(draft=True) if int4 else draft_tensors()):
        v = header.pop(key)
        lo, hi = v['data_offsets']
        size = math.prod(shape) * {'U32': 4, 'U8': 1, 'BF16': 2, 'F16': 2}[dtype]
        if (v['shape'] != shape or v['dtype'] != dtype or hi - lo != size or
                not 0 <= lo < hi <= spec['files']['model.safetensors'][0] - n - 8):
            raise ValueError('invalid assistant tensor: ' + key)
        # The source header is odd-sized. Only the final bank views require alignment.
        result.append(f'0 {n + 8 + lo} {size}\n')
    if header or len(result) != (153 if int4 else 173):
        raise ValueError('unexpected assistant tensor inventory')
    return ''.join(result).encode('ascii')


@contextlib.contextmanager
def package(root, authenticate=False, *, draft=False, vision=False, int4=False):
    if draft and vision:
        raise ValueError('image weights belong to the target')
    spec = IMAGE_SPEC if vision else DRAFT if draft else SPEC
    receipt_name = ('glimmer-image.auth.json' if vision else
                    'glimmer-dflash2.auth.json' if draft else RECEIPT)
    if int4:
        spec = INT4_DRAFT if draft else INT4
        receipt_name = 'glimmer-int4-dflash2.auth.json' if draft else 'glimmer-int4.auth.json'
    root = Path(root).absolute()
    if root.resolve(strict=True) != root:
        raise ValueError('package path must not traverse symlinks')
    with contextlib.ExitStack() as stack:
        def opened(name):
            fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            f = stack.enter_context(os.fdopen(fd, 'rb'))
            identity(fd)
            return f

        files = {name: opened(name) for name in spec['files']}
        ids = {name: identity(f.fileno()) for name, f in files.items()}
        record = {'source': spec, 'identity': ids}
        for name, values in ids.items():
            if values[2] != spec['files'][name][0]:
                raise ValueError('wrong file size: ' + name)
        if authenticate:
            for name, f in files.items():
                verify(f.fileno(), name, spec)
                print('verified', name, flush=True)
        else:
            receipt = opened(receipt_name)
            s = os.fstat(receipt.fileno())
            if (s.st_uid != os.getuid() or s.st_mode & 0o077 or s.st_nlink != 1 or
                    s.st_size > 65536 or json.load(receipt) != record):
                raise ValueError('receipt mismatch; reauthenticate this package')
            # Only the pinned template and tokenizer are interpreted by Python.
            for name in (('config.json',) if draft else ('chat_template.jinja', 'tokenizer.json')):
                verify(files[name].fileno(), name, spec)
        table = (draft_layout(files, int4=int4) if draft else
                 layout(files, vision=vision or (int4 and authenticate), int4=int4))
        if any(identity(f.fileno()) != ids[name] for name, f in files.items()):
            raise ValueError('file changed during admission')
        if authenticate:
            with tempfile.NamedTemporaryFile(dir=root, mode='w', delete=False) as temp:
                json.dump(record, temp, sort_keys=True)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp.name, root / receipt_name)
        yield files, table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['authenticate', 'check'])
    parser.add_argument('directory', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dflash2', action='store_true')
    mode.add_argument('--vision', action='store_true')
    parser.add_argument('--int4', action='store_true')
    args = parser.parse_args()
    with package(args.directory, args.action == 'authenticate', draft=args.dflash2,
                 vision=args.vision, int4=args.int4) as (_, table):
        spec = (INT4_DRAFT if args.dflash2 else INT4) if args.int4 else (DRAFT if args.dflash2 else SPEC)
        print(spec['repo'],
              spec['revision'], len(table.splitlines()), 'tensors')
