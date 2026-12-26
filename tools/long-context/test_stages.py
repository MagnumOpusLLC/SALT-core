"""Offline contract tests. No CUDA, weights, checkpoint creation or inference."""
import contextlib
import io
import os
import sys
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefill_stages as stages


class StageTests(unittest.TestCase):
    flags = '--states saved --runner bin --results result --target target --draft draft --request req --ids ids'.split()

    def plan(self, options):
        args = stages.parse_args(self.flags + options.split())
        with patch.object(stages, 'process') as launch:
            stages.execute(args, None, None)
        return [call.args[-2:] for call in launch.call_args_list]

    def test_failed_monitor_start_reaps_process(self):
        with tempfile.TemporaryDirectory() as path, contextlib.ExitStack() as stack:
            root = Path(path)
            runner = root / 'runner'
            runner.write_bytes(b'fixture')
            args = SimpleNamespace(states=root, runner=runner, target=root, draft=root,
                                   identities={runner: stages.hashlib.sha256(b'fixture').hexdigest()})
            handle = stack.enter_context(runner.open('rb'))
            setup = SimpleNamespace(SHARDS=['fixture'], package=lambda *args, **kw:
                                    contextlib.nullcontext(({'fixture': handle, 'model.safetensors': handle}, b'')))
            stack.enter_context(patch.object(stages.subprocess, 'run', return_value=SimpleNamespace(returncode=1)))
            stack.enter_context(patch.object(stages.subprocess, 'check_output', return_value=''))
            mock = stack.enter_context(patch.object(stages.subprocess, 'Popen')).return_value
            mock.poll.return_value = None
            mock.stdin.closed = mock.stdout.closed = False
            stack.enter_context(patch.object(stages.threading.Thread, 'start', side_effect=RuntimeError('start failed')))
            with self.assertRaisesRegex(RuntimeError, 'start failed'):
                stages.process(args, setup, None, 0, 0)
            mock.terminate.assert_called_once()
            mock.wait.assert_called_once()
            mock.stdin.close.assert_called_once()
            mock.stdout.close.assert_called_once()

    def test_one_position_never_calls_producer(self):
        for pos in stages.STAGES:
            self.assertEqual(self.plan(f'--replay {pos}'), [(pos, 0)])

    def test_no_implicit_prefix(self):
        for options in ('', '--collect --reference-runner ref', '--collect --through 8192',
                        '--replay 0', '--replay 524288 --through 1044480', '--replay 524288 --resume 8192',
                        '--replay 524288 --reference-runner ref', '--replay 4096 --collect',
                        '--collect --reference-runner ref --resume 8192 --through 4096'):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    stages.parse_args(self.flags + options.split())

    def test_decode_is_explicit_replay_only(self):
        for track in ('bf16-c99', 'bf16-split'):
            opt = '--decode-probe ' + track + ' --output-cap 64'
            self.assertEqual(self.plan('--replay 524288 ' + opt), [(524288, 0)])
            for invalid in ('--list ' + opt, '--collect --through 4096 --reference-runner ref ' + opt,
                            '--replay 4096 --bf16-probe ' + opt, '--replay 4096 --output-cap 16',
                            '--replay 4096 --decode-probe ' + track + ' --output-cap 257'):
                with self.subTest(options=invalid), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        stages.parse_args(self.flags + invalid.split())

    def test_bounded_collection(self):
        self.assertEqual(self.plan('--collect --reference-runner ref --through 8192'),
                         [(0, 4096), (4096, 0), (4096, 8192), (8192, 0)])
        self.assertEqual(self.plan('--collect --reference-runner ref --resume 262144 --through 524288'),
                         [(262144, 524288), (524288, 0)])

    def test_725k_is_an_aligned_explicit_stop(self):
        collect = '--collect --reference-runner ref --resume 524288 --through '
        self.assertEqual(self.plan(collect + '724992'), [(524288, 724992), (724992, 0)])
        self.assertEqual(self.plan(collect + '1044480'), [(524288, 1044480), (1044480, 0)])
        self.assertEqual(self.plan('--collect --reference-runner ref --resume 724992 --through 1044480'),
                         [(724992, 1044480), (1044480, 0)])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            stages.parse_args(self.flags + (collect + '725000').split())

    def test_missing_checkpoint_stops_before_model_open(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ['tool', '--states', directory, *self.flags[2:], '--replay', '524288']
            with patch.object(sys, 'argv', argv), patch.object(stages, 'process') as launch, \
                    patch.object(stages.os, 'umask'), patch.object(stages.resource, 'setrlimit'):
                with self.assertRaises(FileNotFoundError) as error:
                    stages.main()
                self.assertEqual(Path(error.exception.filename), Path(directory) / '524288.json')
                launch.assert_not_called()
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_pins_reject_stale_or_redirected_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('524288.kv', '524288.next'):
                with open(root / name, 'xb', opener=lambda p, f: os.open(p, f, 0o600)) as stream:
                    stream.write(b'test-only')
            before = stages.pins(root, 524288, 'fixture')
            with (root / '524288.next').open('ab') as stream:
                stream.write(b'changed')
            self.assertNotEqual(before, stages.pins(root, 524288, 'fixture'))
            (root / '524288.kv').rename(root / 'moved')
            (root / '524288.kv').symlink_to(root / 'moved')
            with self.assertRaises(ValueError):
                stages.pins(root, 524288, 'fixture')

    # Native receipt from the first exact 524288 -> 528384 candidate.
    pins = {'kv': [0, 0, 2283274450], 'reference': [0, 0, 228327634]}
    events = [
        'FILE restore 524288.kv bytes=2283274450 ns=194490972',
        'BEGIN test start=524288 end=528384',
        'END test start=524288 rows=4096 end=528384 ns=190410595579 visits=52 fences=1 projections=3328 peak=25381007360 head=0',
        'FILE matched 524288.next bytes=228327634 ns=39161484',
    ]

    def test_rate_excludes_restore_and_compare(self):
        result = stages.sample(self.events, 524288, 1048320, self.pins)
        self.assertAlmostEqual(result['ms_per_input'], 46.48696181127929)
        self.assertAlmostEqual(result['input_tokens_per_second'], 21.51140795261364)
        self.assertEqual(result['restore_ns'], 194490972)
        self.assertEqual(result['matched_bytes'], 228327634)

    def test_bf16_measurement_is_not_a_match(self):
        events = self.events.copy()
        events[-1] = events[-1].replace('matched', 'measured') + ' different_bytes=42 bf16_payload_sha256=' + 'ab'*32
        with self.assertRaises(RuntimeError):
            stages.sample(events, 524288, 1048320, self.pins)
        with self.assertRaises(RuntimeError):
            stages.sample(self.events, 524288, 1048320, self.pins, bf16=True)
        result = stages.sample(events, 524288, 1048320, self.pins, bf16=True)
        self.assertEqual(result['different_bytes'], 42)
        self.assertNotIn('matched_bytes', result)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            stages.parse_args(self.flags + '--bf16-probe --collect --through 8192 --reference-runner ref'.split())

    def test_refuse_unproven_timing(self):
        changes = [(0, '524288.kv', '4096.kv'), (1, 'test', 'prefix'), (2, 'rows=4096', 'rows=512'),
                   (2, 'head=0', 'head=1'), (2, 'fences=1', 'fences=2'), (2, 'visits=52', 'visits=0'),
                   (3, 'matched', 'export'), (3, '228327634', '0')]
        for i, old, new in changes:
            bad = self.events.copy()
            bad[i] = bad[i].replace(old, new)
            with self.subTest(change=old), self.assertRaises(RuntimeError):
                stages.sample(bad, 524288, 1048320, self.pins)
        for bad in (self.events[:-1], self.events * 2, ['BEGIN prefix'] + self.events):
            with self.assertRaises(RuntimeError):
                stages.sample(bad, 524288, 1048320, self.pins)


if __name__ == '__main__':
    unittest.main()
