"""Admission and formatting checks. Optional positional argument: authenticated model directory."""
import base64
import io
import json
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
PACKAGE = Path(sys.argv.pop(1)) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else None
REQUEST = json.loads((HERE / 'qualification.json').read_bytes())


class Contract(unittest.TestCase):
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
        self.assertEqual(f.content(encode(answer)), 'Paris')
        self.assertEqual(f.content(encode(hidden + start + 'assistant' + answer)), 'Paris')
        self.assertEqual(f.content(encode(hidden)), '')
        self.assertEqual(f.content(encode(' to=self' + marker + 'private')), '')


if __name__ == '__main__':
    unittest.main()
