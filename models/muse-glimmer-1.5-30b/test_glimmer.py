"""Admission and formatting checks. Optional positional argument: authenticated model directory."""
import base64
import hashlib
import io
import json
import struct
import subprocess
import tempfile
import time
import math
import os
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'server/model'))
import glimmer_backend as adapter

setup = adapter._package_module()
INT4 = os.getenv('GLIMMER_QUANT') == 'int4'
IMAGE_RECEIPT = 'glimmer-int4.auth.json' if INT4 else 'glimmer-image.auth.json'
PACKAGE = (Path(sys.argv.pop(1)) if __name__ == '__main__' and len(sys.argv) > 1
           and not sys.argv[1].startswith('-') else None)
REQUEST = json.loads((HERE / 'qualification.json').read_bytes())


def verify_stream_ids(path, streamed, replay):
    """Compare the streamed turn's explicit GLKV001 export to an independent
    nonstreaming continuation. Do not infer equality from absent SSE arrays.
    """
    if 'prompt_ids' in streamed or 'token_ids' in streamed:
        raise ValueError('unexpected token arrays on SSE')
    prompt, output = replay.get('prompt_ids'), replay.get('token_ids')
    if not isinstance(prompt, list) or not prompt or not isinstance(output, list) or not output:
        raise ValueError('missing nonstreaming token reference')
    session = streamed['session']
    start = session['loaded_tokens'] + session['prefill_tokens']
    pos = streamed['position']
    if (replay['position'] != pos or session['suffix_tokens'] != len(prompt) or
            start + len(output) != pos + 1 or not 0 < len(prompt) <= start <= pos < 1048576):
        raise ValueError('invalid continuation geometry')
    with path.open('rb') as f:
        digest = hashlib.sha256()
        for part in iter(lambda: f.read(1048576), b''):
            digest.update(part)
        if digest.hexdigest() != path.name:
            raise ValueError('checkpoint digest mismatch')
        f.seek(0)
        header = struct.unpack('<8s32s5I', f.read(60))
        if header[0] != b'GLKV001\0' or header[2] != pos or header[-1] != output[-1]:
            raise ValueError('wrong checkpoint boundary')
        f.seek(60 + 4 * (start - len(prompt)))
        count = len(prompt) + len(output)
        if struct.unpack(f'<{count}I', f.read(4 * count)) != tuple(prompt + output):
            raise ValueError('stream journal differs from replay IDs')


class Contract(unittest.TestCase):
    def test_stalled_turn_write_retires_child(self):
        # A real child reads admission, then stops consuming the prompt.
        code = """
import sys, time
assert input() == 'STATUS'
print('{"position":0,"turns":0,"pending":false,"effort":0}', flush=True)
assert input().startswith('TURN ')
print('START', flush=True)
time.sleep(8)
"""
        server = adapter.Server.__new__(adapter.Server)
        server.info = {'context_tokens': 1048576}
        server.append, server._retired, server.request_timeout = True, False, 1
        with subprocess.Popen([sys.executable, '-I', '-c', code], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as server.child:
            os.set_blocking(server.child.stdin.fileno(), False)
            start = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, 'write deadline'):
                server.complete(([200000] * 300000, 'low'), 1, False)
            self.assertLess(time.monotonic() - start, 4)
            self.assertTrue(server._retired)
            self.assertIsNotNone(server.child.poll())
            self.assertTrue(server.child.stdin.closed and server.child.stdout.closed)

    def test_native_write_resumes_partial_frames(self):
        data = b'test' * 65536
        server = adapter.Server.__new__(adapter.Server)
        code = 'import sys; assert sys.stdin.buffer.read() == b"test" * 65536'
        with subprocess.Popen([sys.executable, '-I', '-c', code], stdin=subprocess.PIPE) as server.child:
            os.set_blocking(server.child.stdin.fileno(), False)
            server._write_native(data, time.monotonic() + 4)
            server.child.stdin.close()
            self.assertEqual(server.child.wait(timeout=4), 0)

    def test_checkpoint_error_frames(self):
        server = adapter.Server.__new__(adapter.Server)
        server.request_timeout, server._retired = 1, False
        server._write_native = lambda *args: None
        digest = 'e' * 64
        for status, frame in ((409, 'CONFLICT checkpoint'), (500, 'ERROR checkpoint'),
                              (500, 'UNSYNCED checkpoint ' + digest)):
            server._read = lambda remaining: (frame + '\n').encode()
            with self.assertRaises(adapter.CheckpointError) as error:
                server.control('EXPORT')
            self.assertEqual(error.exception.status, status)
            self.assertEqual(error.exception.details.get('id'), digest if frame.startswith('UNSYNCED') else None)
            self.assertFalse(server._retired)

    def test_sse_requires_verified_export_and_no_id_arrays(self):
        session = dict(loaded_tokens=2, suffix_tokens=1, prefill_tokens=2)
        streamed = dict(position=5, session=session)
        replay = dict(streamed, prompt_ids=[200022], token_ids=[9, 10])
        with tempfile.TemporaryDirectory() as root:
            # Only the file prefix and token journal are read by this test helper.
            payload = struct.pack('<8s32s5I6I', b'GLKV001', bytes(32), 5, 2, 0, 4, 10,
                                  200000, 42, 200008, 200022, 9, 10)
            path = Path(root) / hashlib.sha256(payload).hexdigest()
            path.write_bytes(payload)
            verify_stream_ids(path, streamed, replay)
            for other in (streamed, dict(replay, token_ids=[10, 10]), dict(replay, prompt_ids=[7])):
                with self.assertRaises(ValueError):
                    verify_stream_ids(path, streamed, other)
            path.write_bytes(payload[:-1])
            with self.assertRaises(ValueError):
                verify_stream_ids(path, streamed, replay)

    def test_last_row_prefill(self):
        count = adapter._int4_activation_rows
        self.assertEqual(count({}, 4096, 385), 932434)
        for prompt, projections in ((1, 417), (512, 417), (513, 827), (4096, 3287)):
            meta = {'metal_graph': {'last_row_prefill': True},
                    'gpu': {'prefill_projections': projections}}
            self.assertEqual(count(meta, prompt, 385, pl30=True),
                             51 * 4 * prompt + prompt + 3 + 1 + 209 * 385)
            with self.assertRaises(ValueError):
                count(meta, prompt, 385)
            for bad in (projections + 1, projections - 1, float(projections)):
                meta['gpu']['prefill_projections'] = bad
                with self.assertRaises(ValueError):
                    count(meta, prompt, 385, pl30=True)
        meta['gpu']['prefill_projections'] = 3287
        for bad in (False, 1, None, 'true'):
            meta['metal_graph']['last_row_prefill'] = bad
            with self.assertRaises(ValueError):
                count(meta, 4096, 385, pl30=True)

    def test_only_language_shards(self):
        tensors = list(setup.tensors())
        self.assertEqual(len(tensors), 1463)
        self.assertEqual(len({name for name, _, _ in tensors}), len(tensors))
        self.assertEqual(len(setup.SHARDS), 3)
        self.assertEqual(sum(setup.SPEC['files'][s][0] for s in setup.SHARDS), 16019601952)
        self.assertEqual(tensors[0], ('model.embed_tokens.weight', 'U32', [202048, 832]))
        self.assertEqual(tensors[-3], ('lm_head.weight', 'U32', [202048, 832]))
        self.assertIn(('model.layers.51.mlp.down_proj.scales', 'BF16', [6656, 312]), tensors)

    def test_meta_inventory(self):
        for draft, expected, total in ((True, 153, 1750399488), (False, 2772, 16019885056)):
            spec = list(setup.packed_tensors(draft=draft, vision=not draft))
            self.assertEqual(len(spec), expected)
            self.assertEqual(len({k for k, _, _ in spec}), expected)
            self.assertEqual(sum(math.prod(shape) * (1 if dtype in ('U8', 'I8') else 2)
                                 for _, dtype, shape in spec), total)
        with self.assertRaises(ValueError):
            setup.check_fractional({'quantization_config': dict(quant_method='fractional_q4',
                                                               bits=4, format='packed', group_size=64)})

    def test_vision_inventory(self):
        shapes = dict(setup.vision_tensors())
        self.assertEqual(len(shapes), 809)
        self.assertEqual(shapes['vision_tower.layers.49.mlp.fc2.weight'], [1536, 8960])
        self.assertEqual(shapes['vision_projection.weight'], [6656, 4096])
        self.assertEqual(sum(2 * shape[0] * (shape[1] if len(shape) > 1 else 1)
                             for shape in shapes.values()), 3843691520)

    @unittest.skipUnless(PACKAGE and (PACKAGE / IMAGE_RECEIPT).exists(), 'optional vision package')
    def test_authenticated_image(self):
        from PIL import Image
        with setup.package(PACKAGE, vision=True, int4=INT4) as (files, table):
            f = adapter.Framing(files, vision=True)
            self.assertEqual(len(table.splitlines()), 2772 if INT4 else 2272)
            files['config.json'].seek(0)
            config = json.load(files['config.json'])
            for flag in (False, None, 1):
                config['vision_config']['use_ij_pos_encoding'] = flag
                config_file = io.BytesIO(json.dumps(config).encode())
                files['model.safetensors.index.json'].seek(0)
                with self.assertRaisesRegex(ValueError, 'vision geometry'):
                    setup.layout(dict(files, **{'config.json': config_file}), vision=True, int4=INT4)
        text = {'type': 'text', 'text': 'What color?'}
        def framed(parts):
            return f.prompt(dict(REQUEST, messages=[{'role': 'user', 'content': parts}]), 16384, 256)
        def image(url):
            return {'type': 'image_url', 'image_url': {'url': url}}
        for mime, fmt in [('png', 'PNG'), ('jpeg', 'JPEG')]:
            buf = io.BytesIO()
            Image.new('RGB', (112, 56), 'red').save(buf, fmt)
            url = 'data:image/' + mime + ';base64,' + base64.b64encode(buf.getvalue()).decode()
            for parts in [[text, image(url)], [image(url), text]]:
                (ids, _, (h, w, rgb)), _, _ = framed(parts)
                self.assertEqual((h, w, len(rgb)), (4, 8, 112 * 56 * 3))
                start = ids.index(200080)
                self.assertEqual(ids[start:start + 10], [200080] + [200092] * 8 + [200081])
            for bad in [[image(url), image(url)], [image(url)], [text, image('https://example.org')],
                        [text, image('data:image/png;base64,!!!')], [text, image('file:///tmp/foo')],
                        [text, image(url.replace(mime, 'webp'))], [image(url), {'type': 'video'}],
                        [image(url), dict(text, text='<|patch|>')]]:
                with self.assertRaises(ValueError):
                    framed(bad)
        f.vision = False
        with self.assertRaises(ValueError):
            framed([image(url), text])

    def test_dflash2_inventory(self):
        tensors = list(setup.draft_tensors())
        self.assertEqual(len(tensors), 173)
        self.assertEqual(len(set(k for k, _, _ in tensors)), 173)
        self.assertIn(('fc.weight', 'U32', [6656, 4160]), tensors)
        self.assertIn(('candidate_selector.successor_codebook', 'BF16', [202048, 256]), tensors)
        self.assertIn(('layers.4.attention_conv.base_kernel', 'BF16', [2, 2, 6656]), tensors)
        with self.assertRaises(ValueError):
            setup.draft_layout({'config.json': io.BytesIO(b'{"architectures":[]}')})

    def test_checkpoint_selector(self):
        self.assertTrue(adapter.valid_id('0' * 64))
        for value in (None, 123, '../data', 'a' * 65, 'A' * 64, '0' * 64 + '\n'):
            self.assertFalse(adapter.valid_id(value))

    def test_append_tile_accounting(self):
        # Two rows straddling the ring need two physical tiles per layer.
        meta = {'metal_graph': {'last_row_prefill': True}, 'gpu': {'prefill_projections': 827}}
        self.assertEqual(adapter._int4_activation_rows(meta, 2, 0, pl30=True, start=2559), 414)
        with self.assertRaises(ValueError):
            adapter._int4_activation_rows(meta, 2, 0, pl30=True, start=2560)

    def test_no_silent_controls(self):
        for key, value in [('stream', True), ('temperature', 1), ('temperature', False),
                           ('top_p', 1), ('top_k', 20), ('seed', 1), ('tools', []),
                           ('salt_proof_state', True), ('max_tokens', 257), ('max_tokens', True),
                           ('model', 'qwen4-35b-a3b'), ('reasoning_effort', 'other'),
                           ('messages', [{'role': 'user', 'content': '<｜message｜>'}]),
                           ('messages', [{'role': 'user', 'content': '<|eot|>'}])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                adapter.Framing.prompt(None, dict(REQUEST, **{key: value}), 16384, 256)

    def test_wrong_shape(self):
        cfg = {'quantization': {}, 'text_config': {}}
        with self.assertRaisesRegex(ValueError, 'quantization'):
            setup.layout({'config.json': io.BytesIO(json.dumps(cfg).encode())})

    @unittest.skipUnless(PACKAGE, 'optional package test')
    def test_authenticated_template(self):
        with setup.package(PACKAGE, int4=INT4) as (files, table):
            f = adapter.Framing(files)
            self.assertEqual(len(table.splitlines()), 1463)
            self.assertEqual(sum(int(line.split()[2]) for line in table.splitlines()), 14364686336 if INT4 else 15670313984)
        (ids, effort), cap, proof = f.prompt(REQUEST, 16384, 256)
        self.assertEqual((len(ids), effort, cap, proof), (155, 'low', 64, False))
        self.assertEqual(ids[:4], [200000, 200022, 15651, 200023])
        self.assertEqual(ids[-3:], [200008, 200022, 140680])
        self.assertEqual(f.prompt(REQUEST, 16384, 256)[0][0], ids)
        encode = lambda s: f.tokenizer.encode(s, add_special_tokens=False).ids
        marker = f.tokenizer.id_to_token(adapter.MESSAGE)
        start = f.tokenizer.id_to_token(adapter.START)
        hidden = ' to=self' + marker + 'private<|eom|>'
        answer = ' to=user' + marker + 'Paris<|eot|>'
        # Compare the actual cumulative template against the cached token
        # path plus one pending EOT and just the second user suffix.
        messages = REQUEST['messages'] + [{'role': 'assistant', 'content': 'Paris',
                                            'reasoning_content': 'private'}] + REQUEST['messages']
        combined = f.template.render(messages=messages, bos_token='<|begin_of_text|>',
                                     reasoning_effort='low', current_date=None, add_generation_prompt=True)
        self.assertEqual(encode(combined), ids + encode(hidden + start + 'assistant' + answer)
                         + ids[ids.index(200008) + 1:])
        self.assertEqual(f.content(encode(answer)), 'Paris')
        self.assertEqual(f.content(encode(hidden + start + 'assistant' + answer)), 'Paris')
        self.assertEqual(f.content(encode(hidden)), '')
        self.assertEqual(f.content(encode(' to=self' + marker + 'private')), '')


if __name__ == '__main__':
    unittest.main()
