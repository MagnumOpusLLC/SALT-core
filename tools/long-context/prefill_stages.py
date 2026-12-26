"""Measure one restored long-context PREFILL wave (Glimmer INT4, GB10)."""
import argparse
import array
import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]

STAGES = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 724992, 1044480)
TARGET = 'a40eef960bfbb0afd41ced4ba1fc168f46d968bf'
DRAFT = '1966a87abdb368b106ae19d1382667ecf6d0b928'


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def identity(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError(f'unsafe stage artifact: {path}')
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def record(path, value):
    tmp = path.with_name(path.name + '.part')
    with tmp.open('x') as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def pins(folder, pos, prompt):
    return dict(position=pos, target=TARGET, assistant=DRAFT, ids=prompt,
                kv=identity(folder / f'{pos}.kv'), reference=identity(folder / f'{pos}.next'))


def checkpoint(folder, pos, prompt=None):
    path = folder / f'{pos}.json'
    identity(path)
    saved = json.loads(path.read_bytes())
    if saved['pins'] != pins(folder, pos, prompt or saved['pins']['ids']):
        raise ValueError(f'stage identity drift: {pos}')
    base = saved['producer']
    if (base['dest'] != pos or base['exit'] != 0 or not base['ms_per_input'] > 0
            or not base['gpu_samples'] or not base['runner']):
        raise ValueError(f'incomplete reference: {pos}')
    return base


def sample(events, pos, total, pinned, *, bf16=False):
    # Only this interval is timed. Refuse any producer work in a replay.
    n = min(total - pos, 4096)
    if len(events) != 4 or events[1] != f'BEGIN test start={pos} end={pos+n}':
        raise RuntimeError('expected restore, one test, comparison only')
    io = {}
    for line, verb, ext, key in ((events[0], 'restore', 'kv', 'kv'),
                                 (events[3], 'measured' if bf16 else 'matched', 'next', 'reference')):
        words = line.split()
        if words[:3] != ['FILE', verb, f'{pos}.{ext}']:
            raise RuntimeError(f'missing {verb} evidence')
        fields = dict(item.split('=') for item in words[3:])
        if int(fields['bytes']) != pinned[key][2] or int(fields['ns']) < 0:
            raise RuntimeError(f'inconsistent {verb} evidence')
        io[verb + '_bytes'] = int(fields['bytes'])
        io[verb + '_ns'] = int(fields['ns'])
        if verb == 'measured':
            digest = fields['bf16_payload_sha256']
            diff = int(fields['different_bytes'])
            if len(digest) != 64 or len(bytes.fromhex(digest)) != 32 or not 0 <= diff <= io['measured_bytes']:
                raise RuntimeError('invalid BF16 measurement')
            io.update(different_bytes=diff, bf16_payload_sha256=digest,
                      arithmetic='salt-fractional-bf16-attn-v1', prefix='ordered-control')
    if not events[2].startswith('END test '):
        raise RuntimeError('missing native timer')
    test = {k: int(v) for k, v in (item.split('=') for item in events[2].split()[2:])}
    if (test['start'] != pos or test['end'] != pos+n or test['rows'] != n or test['ns'] <= 0
            or test['head'] != int(pos+n == total) or test['fences'] != 1 or test['visits'] != 52):
        raise RuntimeError('single-wave check failed')
    return dict(position=pos, rows=n, prefill_ns=test['ns'], ms_per_input=test['ns']/n/1e6,
                input_tokens_per_second=n*1e9/test['ns'], **io)


def decode_sample(events, pos, total, pinned, cap):
    rows = min(total - pos, 4096)
    end = pos + rows
    if len(events) != 4 or events[1] != f'BEGIN test start={pos} end={end}':
        raise RuntimeError('expected restore, one terminal wave and decode')
    def fields(i, prefix):
        if not events[i].startswith(prefix + ' '):
            raise RuntimeError(f'expected {prefix}')
        return dict(item.split('=') for item in events[i][len(prefix):].split())
    restore = fields(0, f'FILE restore {pos}.kv')
    test = {k: int(v) for k, v in fields(2, 'END test').items()}
    data = fields(3, 'DECODE')
    tokens = [int(t) for t in data.pop('ids').split(',')]
    tail = {k: int(v) for k, v in data.items()}
    n = len(tokens)
    if (int(restore['bytes']) != pinned['kv'][2] or int(restore['ns']) < 0 or
            test['start'] != pos or test['end'] != end or test['rows'] != rows or
            test['head'] != 1 or test['visits'] != 52 or test['fences'] != 1 or test['ns'] <= 0 or
            test['projections'] != ((rows+511)//512)*416+1 or tail['start'] != end or
            not 2 <= n <= cap or tail['count'] != n or tail['position'] != end+n-1 or
            any(not 0 <= t < 202048 for t in tokens) or any(t in (200001, 200008) for t in tokens[:-1]) or
            (n < cap and tokens[-1] not in (200001, 200008)) or tail['blocks'] < 1 or
            tail['committed'] + tail['ordinary'] != n-1 or tail['ordinary'] < 0 or
            not tail['blocks'] <= tail['committed'] <= tail['rows'] <= 8*tail['blocks'] or
            tail['launches'] != tail['blocks'] + tail['ordinary'] or tail['target_ns'] <= 0 or
            tail['draft_ns'] <= 0 or tail['ns'] < tail['target_ns'] + tail['draft_ns']):
        raise RuntimeError('invalid decode sample')
    return dict(prefix='ordered-control', position=pos, rows=rows, restore_ns=int(restore['ns']),
                prefill_ns=test['ns'], ms_per_input=test['ns']/rows/1e6, output_ids=tokens,
                decode=tail, ms_per_advance=tail['ns']/(n-1)/1e6,
                ms_per_target_block=tail['target_ns']/tail['blocks']/1e6)


def process(args, setup, ids, start, dest):
    root = args.states
    runner = args.reference_runner if dest else args.runner
    binary = hashlib.sha256(runner.read_bytes()).hexdigest()
    if binary != args.identities[runner]:
        raise ValueError('stage runner changed')

    def verify():
        if start:
            base = checkpoint(root, start, args.prompt)
            if dest and base['runner'] != binary:
                raise ValueError('cannot resume with a different reference binary')
            return base
    verify()
    if dest and any((root / f'{dest}.{ext}').exists() for ext in ('kv', 'next', 'json')):
        raise FileExistsError(dest)
    if dest and shutil.disk_usage(root).free < 20_000_000_000:
        raise RuntimeError('insufficient free space')
    if any(subprocess.run(['pgrep', '-x', name], stdout=subprocess.DEVNULL).returncode != 1
           for name in ('glimmer-native', 'glimmer-prefill')):
        raise RuntimeError('another Glimmer process is present')
    samples = subprocess.check_output(['nvidia-smi', 'pmon', '-s', 'um', '-c', '2'], text=True)
    if any(row.split()[3].isdigit() and int(row.split()[3]) for row in samples.splitlines()
           if row.strip() and not row.startswith('#')):
        raise RuntimeError('GPU already active')
    print(stamp(), 'OPEN', start, '->', dest, flush=True)
    with setup.package(args.target, int4=True) as (files, layout), \
            setup.package(args.draft, int4=True, draft=True) as (side, extra):
        fds = tuple(files[name].fileno() for name in setup.SHARDS) + (side['model.safetensors'].fileno(),)
        command = [str(runner), '8', '32', *map(str, fds), '--int4']
        stop = threading.Event()
        errors = []
        peak = 0
        active = 0
        def monitor():
            nonlocal peak, active
            beat = time.monotonic() + 10
            while not stop.wait(.2):
                try:
                    rss = sum(int(Path(f'/proc/{pid}/statm').read_text().split()[1])
                              for pid in (os.getpid(), proc.pid)) * os.sysconf('SC_PAGE_SIZE')
                    peak = max(peak, rss)
                    if rss >= 34_000_000_000:
                        raise RuntimeError(f'RSS cutoff {rss}')
                    if time.monotonic() >= beat:
                        sample = subprocess.check_output(['nvidia-smi', 'pmon', '-s', 'um', '-c', '1'],
                                                         text=True, timeout=6)
                        busy = {int(row.split()[1]): int(row.split()[3]) for row in sample.splitlines()
                                if row.strip() and not row.startswith('#') and row.split()[3].isdigit()
                                and int(row.split()[3])}
                        if any(pid != proc.pid for pid in busy):
                            raise RuntimeError(f'foreign GPU activity {busy}')
                        active += proc.pid in busy
                        print(stamp(), 'LIVE', proc.pid, 'peak', peak, 'SM%', busy.get(proc.pid, 0), flush=True)
                        beat += 10
                except Exception as err:
                    if proc.poll() is None:
                        errors.append(str(err))
                        proc.terminate()
                    return
        watcher = threading.Thread(target=monitor)
        lines = []
        proc = subprocess.Popen(command, pass_fds=fds, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            watcher.start()
            if proc.stdin is None or proc.stdout is None:
                raise RuntimeError('missing native pipes')
            proc.stdin.write(layout + extra)
            proc.stdin.flush()
            ready = proc.stdout.readline().decode().strip()
            print(stamp(), 'pid', proc.pid, ready, flush=True)
            parts = ready.split()
            expected = 'glimmer-int4-bf16-attn-v1' if args.bf16_probe else 'glimmer-int4-v1'
            if args.decode_probe:
                expected = 'glimmer-int4-' + args.decode_probe + '-v1'
            if (parts[:7] != ['READY', expected, '1048576', '512', '256', '8', '681'] or
                    parts[8:] != ['4464312320', 'cuda-resident', 'dflash2'] or int(parts[7]) >= 32_000_000_000):
                raise RuntimeError('stage startup mismatch')
            frame = (f'DECODE {len(ids)} 256 {start} 0 {args.output_cap}' if args.decode_probe else
                     f'WAVE {len(ids)} 256 {start} {dest}')
            proc.stdin.write((frame+'\n').encode())
            proc.stdin.write(ids.tobytes())
            proc.stdin.close()
            for line in proc.stdout:
                text = line.decode().strip()
                print(stamp(), text, flush=True)
                lines.append(text)
            if proc.wait() or errors:
                raise RuntimeError((proc.returncode, errors))
        finally:
            stop.set()
            if watcher.ident is not None:
                watcher.join()
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None and not pipe.closed:
                    try:
                        pipe.close()
                    except BrokenPipeError:
                        pass
    base = verify()
    tests = [dict(item.split('=') for item in line.split()[2:]) for line in lines if line.startswith('END test ')]
    references = [dict(item.split('=') for item in line.split()[2:]) for line in lines if line.startswith('END reference ')]
    if len(tests) != int(not dest) or len(references) != int(bool(dest)) or errors or not peak or not active:
        raise RuntimeError(('missing execution evidence', tests, errors, peak, active))
    result: dict = dict(start=start, dest=dest, runner=binary, pid=proc.pid, exit=proc.returncode,
                  peak_tree=peak, gpu_samples=active, ready=ready, events=lines, completed=stamp())
    if not dest:
        if base is None:
            raise RuntimeError('no reference checkpoint')
        if args.decode_probe:
            result.update(decode_sample(lines, start, len(ids), pins(root, start, args.prompt), args.output_cap))
            result.update(arithmetic='salt-fractional-' + args.decode_probe + '-v1', output_cap=args.output_cap)
            record(args.results / f'{start}.json', result)
            print(stamp(), f"DECODE measurement position={result['decode']['start']} "
                  f"outputs={len(result['output_ids'])} ms/advance={result['ms_per_advance']:.6f} "
                  f"ms/target-block={result['ms_per_target_block']:.6f} peak_tree_bytes={peak}", flush=True)
            return
        result.update(sample(lines, start, len(ids), pins(root, start, args.prompt), bf16=args.bf16_probe))
        result['reference_runner'] = base['runner']
        result['reference_ms_per_input'] = base['ms_per_input']
        record(args.results / f'{start}.json', result)
        if args.bf16_probe:
            print(stamp(), f"BF16 measurement position={start} rows={result['rows']} "
                  f"{result['ms_per_input']:.6f} ms/input different_bytes={result['different_bytes']} "
                  f"peak_tree_bytes={peak}", flush=True)
            return
        print(stamp(), f"PASS position={start} rows={result['rows']} "
              f"reference={base['ms_per_input']:.6f} candidate={result['ms_per_input']:.6f} ms/input "
              f"{result['input_tokens_per_second']:.3f} input tk/s "
              f"restore_ms={result['restore_ns']/1e6:.3f} matched_bytes={result['matched_bytes']} "
              f"peak_tree_bytes={peak}", flush=True)
        return
    ref = {k: int(v) for k, v in references[0].items()}
    if ref['start'] != dest or ref['rows'] != min(len(ids) - dest, 4096) or ref['fences'] != 1 or ref['visits'] != 52:
        raise RuntimeError('reference wave mismatch')
    result['ms_per_input'] = ref['ns'] / ref['rows'] / 1e6
    record(root / f'{dest}.json', dict(pins=pins(root, dest, args.prompt), producer=result))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--states', required=True, type=Path)
    parser.add_argument('--decode-probe', choices=('bf16-c99', 'bf16-split'),
                        help='terminal next wave, then native DFlash2 decode; ordered input only')
    parser.add_argument('--output-cap', type=int, help='decode probe only, 2..256')
    parser.add_argument('--bf16-probe', action='store_true',
                        help='measure the BF16 runner on an ordered prefix; not an exact replay')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list', action='store_true', help='check saved file identities only; no GPU or weights')
    mode.add_argument('--replay', type=int, choices=STAGES, metavar='POSITION',
                      help='restore this checkpoint and measure exactly one wave')
    mode.add_argument('--collect', action='store_true', help='explicitly build new prefixes; requires --through')
    parser.add_argument('--through', type=int, choices=STAGES, metavar='LAST')
    parser.add_argument('--resume', type=int, choices=STAGES, metavar='SAVED')
    parser.add_argument('--reference-runner', type=Path, help='frozen producer; collection only')
    required = ('runner', 'results', 'target', 'draft', 'request', 'ids')
    for key in required:
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args(argv)
    if args.decode_probe:
        if not args.replay or args.bf16_probe or not 2 <= (args.output_cap or 0) <= 256:
            parser.error('--decode-probe requires --replay and --output-cap 2..256, without --bf16-probe')
    elif args.output_cap is not None:
        parser.error('--output-cap requires --decode-probe')
    if args.bf16_probe and not args.replay:
        parser.error('--bf16-probe requires --replay')
    if args.collect:
        if not args.through or not args.reference_runner or (args.resume or 0) >= args.through:
            parser.error('collection requires --reference-runner and an explicit --through above --resume')
    elif args.through or args.resume or args.reference_runner:
        parser.error('producer options require --collect')
    if not args.list:
        for key in required:
            if not getattr(args, key):
                parser.error(f'missing --{key}')
    return args


def execute(args, setup, ids):
    if args.replay:
        process(args, setup, ids, args.replay, 0)
        return
    if not args.collect:
        raise ValueError('explicit collection required')
    start = args.resume or 0
    for pos in STAGES:
        # Preserve the existing direct 524K → 1M collection unless 725K is requested.
        if pos == 724992 and pos != args.through:
            continue
        if start < pos <= args.through:
            process(args, setup, ids, start, pos)
            process(args, setup, ids, pos, 0)
            start = pos


def main():
    args = parse_args()
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if not args.collect or args.resume:
        folder = args.states.lstat()
        if not stat.S_ISDIR(folder.st_mode) or folder.st_uid != os.getuid() or folder.st_mode & 0o077:
            raise ValueError('private local state directory required')
    if args.list:
        for pos in STAGES:
            if (args.states / f'{pos}.json').exists():
                base = checkpoint(args.states, pos)
                print(f"{pos}  reference={base['ms_per_input']:.6f} ms/input  {base['runner']}")
        return
    if args.replay or args.resume:
        checkpoint(args.states, args.replay or args.resume)
    args.runner = args.runner.resolve(strict=True)
    if args.collect:
        args.reference_runner = args.reference_runner.resolve(strict=True)
    args.identities = {r: hashlib.sha256(r.read_bytes()).hexdigest()
                       for r in (args.runner, args.reference_runner) if r}
    sys.path.insert(0, str(ROOT / 'server/model'))
    backend = importlib.import_module('glimmer_backend')
    setup = backend._package_module()
    if (setup.INT4['revision'], setup.INT4_DRAFT['revision']) != (TARGET, DRAFT):
        raise ValueError('incompatible stage model')
    with setup.package(args.target, int4=True) as (files, _):
        (tokens, _), cap, proof = backend.Framing(files).prompt(json.loads(args.request.read_bytes()), 8388608, 256)
    ids = array.array('i', tokens)
    if (proof or cap != 256 or len(tokens) != 1048320 or ids.itemsize != 4 or sys.byteorder != 'little'
            or tokens != json.loads(args.ids.read_bytes())):
        raise ValueError('original prompt required')
    args.prompt = hashlib.sha256(ids).hexdigest()
    del tokens
    if args.replay or args.resume:
        checkpoint(args.states, args.replay or args.resume, args.prompt)
    if args.collect and not args.resume:
        args.states.mkdir()
    args.results.mkdir()
    print(stamp(), 'INT4', args.identities[args.runner], 'tokens', len(ids), 'ids', args.prompt, flush=True)
    execute(args, setup, ids)


if __name__ == '__main__':
    main()
