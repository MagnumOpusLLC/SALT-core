"""Offline admission regression: a legacy READY line has no prompt capacity."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock


path = Path(__file__).resolve().parents[2] / 'server/model/qwen4_backend.py'
spec = importlib.util.spec_from_file_location('qwen4_backend', path)
assert spec is not None and spec.loader is not None
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)


class CapacityTest(unittest.TestCase):
    def admission(self, suffix, residency=None, mode='off'):
        env = {'SALT_QWEN4_ASSISTANT': mode}
        if residency:
            env['QWEN4_RESIDENCY'] = residency
        limit = 36 if residency == 'full' else 6
        args = SimpleNamespace(host='127.0.0.1', port=0, mem_limit_gb=limit,
                               qwen4_bin=__file__, qwen4_runner=__file__)
        setup = mock.Mock()
        setup.open_authenticated_fd.side_effect = lambda *args: os.open(os.devnull, os.O_RDONLY)
        setup.open_assistant_fd.side_effect = setup.open_authenticated_fd.side_effect
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(backend, '_setup_module', return_value=setup), \
                mock.patch.object(backend.subprocess, 'Popen'), \
                mock.patch.object(backend.ThreadingHTTPServer, '__init__', return_value=None), \
                mock.patch.object(backend.Server, '_read', return_value=b'READY 10 2 3 1' + suffix):
            info = backend.Server(args).info
            if residency == 'seats64':
                setup.open_assistant_fd.assert_called_once_with(Path(__file__).parent, 'dflash')
            else:
                setup.open_assistant_fd.assert_not_called()
            return info

    def test_gb10_ownership(self):
        full = b' cuda-device 9 2 4'
        partial = full + b' 3 25 40 1 9 10'
        for policy, suffix in [('full', full), ('seats64', partial)]:
            info = self.admission(suffix, policy)
            self.assertEqual(info['assistant'], 'off')
            self.assertEqual(info['backend'], 'cuda-device')
            self.assertEqual(info['context_tokens'], 2048)
            self.assertEqual(info['max_output_tokens'], 512)
            self.assertEqual(info['max_content_bytes'], 7168)
            with self.assertRaises(ValueError):
                self.admission(suffix, policy, 'mtp')
            with self.assertRaises(RuntimeError):
                self.admission(partial if policy == 'full' else full, policy)
        with self.assertRaises(RuntimeError):
            self.admission(full + b' 3 25 40 1 9 9', 'seats64')

    def prompt(self, info, content):
        body = {'messages': [{'role': 'user', 'content': content}]}
        return backend._prompt(body, info['max_content_bytes'], info['max_output_tokens'])[0]

    def test_legacy_limit_is_utf8_bytes(self):
        for suffix in (b'', b' metal-mixed'):
            with self.subTest(suffix=suffix):
                info = self.admission(suffix)
                self.assertLessEqual(len(self.prompt(info, 'é' * 50).encode()), 256)
                for content in ('é' * 50 + 'a', 'x' * 256):
                    with self.assertRaises(ValueError):
                        self.prompt(info, content)

    def test_advertised_capacity(self):
        info = self.admission(b' capacity=17408:1024:131072 metal-mixed')
        self.assertEqual(info['max_content_bytes'], 130944)
        self.assertEqual(info['max_output_tokens'], 1024)
        self.assertLessEqual(len(self.prompt(info, 'x' * 130944).encode()), 131072)
        with self.assertRaises(ValueError):
            self.prompt(info, 'x' * 130945)


if __name__ == '__main__':
    unittest.main()
