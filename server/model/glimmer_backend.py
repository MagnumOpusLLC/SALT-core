"""Muse Glimmer 1.5: independent turns or an explicit native append session."""
import base64
import contextlib
import hashlib
import io
import math
import re
import select
import stat
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from http.server import ThreadingHTTPServer

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

import qwen4_backend as transport

MODEL = 'muse-glimmer-1.5-30b'
END = (200001, 200008)
START = 200022
MESSAGE = 200023
EOM = 200007
IMAGE_IDS = (200080, 200092, 200081)
IMAGE_BYTES = 4 * 1024 * 1024
IMAGE_PIXELS = 8 * 1024 * 1024
IMAGE_EDGE = 448


def _image(url, edge=IMAGE_EDGE):
    # No remote requests, paths, animations or decoder format guessing.
    from PIL import Image
    if not isinstance(url, str):
        raise ValueError('image_url requires an inline data URL')
    header, _, data = url.partition(',')
    fmt = {'data:image/png;base64': 'PNG', 'data:image/jpeg;base64': 'JPEG'}.get(header)
    if not fmt or len(data) > 4 * ((IMAGE_BYTES + 2) // 3):
        raise ValueError('expected inline PNG or JPEG up to 4 MiB')
    try:
        raw = base64.b64decode(data, validate=True)
        if not 0 < len(raw) <= IMAGE_BYTES:
            raise ValueError('invalid image size')
        with Image.open(io.BytesIO(raw), formats=[fmt]) as im:
            w, h = im.size
            if (w * h > IMAGE_PIXELS or max(w, h) > 8192 or
                    max(w, h) > 16 * min(w, h) or getattr(im, 'n_frames', 1) != 1):
                raise ValueError('unsupported image geometry')
            # One encoder window. Round the downscaled image to a grid of
            # 2x2 patch groups, minimizing aspect error, then size error.
            scale = min(1.0, edge / max(h, w)) / 28
            def candidates(side):
                x = side * scale
                return (max(1, math.floor(x)), min(edge // 28, max(1, math.ceil(x))))
            gh, gw = min(((y, x) for y in candidates(h) for x in candidates(w)),
                         key=lambda p: (abs(p[0] / p[1] - h / w),
                                        abs(p[0] - h * scale) + abs(p[1] - w * scale)))
            rgb = im.convert('RGB').resize((28 * gw, 28 * gh), Image.Resampling.LANCZOS)
            return 2 * gh, 2 * gw, rgb.tobytes()
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError, OverflowError) as exc:
        raise ValueError('invalid or unsupported still image') from exc


def _package_module():
    path = Path(__file__).resolve().parents[2] / 'models' / MODEL / 'setup.py'
    spec = importlib.util.spec_from_file_location('glimmer_setup', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Glimmer package module is unavailable')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Framing:
    def __init__(self, files, vision=False):
        self.vision = vision
        self.image_edge = IMAGE_EDGE
        self.tokenizer = Tokenizer.from_buffer(files['tokenizer.json'].read())
        if vision:
            from PIL import Image
            if (not hasattr(Image, 'Resampling') or
                    tuple(self.tokenizer.token_to_id(k) for k in
                          ('<|image_start|>', '<|patch|>', '<|image_end|>')) != IMAGE_IDS):
                raise ValueError('Glimmer vision requires Pillow >=9.1 and the pinned tokenizer')
        # Remove only Hugging Face generation annotations. Native append
        # retains the exact generated IDs, not re-tokenized visible answers.
        source = files['chat_template.jinja'].read().decode('utf-8')
        source = source.replace('{%- generation %}', '').replace('{%- endgeneration %}', '')
        self.template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(source)

    def prompt(self, body, max_bytes, max_output):
        allowed = {'model', 'messages', 'max_tokens', 'temperature', 'stream', 'reasoning_effort',
                   'salt_proof_state'}
        if not isinstance(body, dict) or set(body) - allowed or body.get('model', MODEL) != MODEL:
            raise ValueError('unknown model or unsupported Glimmer request field')
        temp = body.get('temperature', 0)
        effort = body.get('reasoning_effort', 'low')
        if (type(temp) not in (float, int) or temp != 0 or body.get('stream', False) is not False or
                body.get('salt_proof_state', False) is not False or
                effort not in ('low', 'medium', 'high', 'xhigh')):
            raise ValueError('Glimmer supports greedy, nonstreaming, proof-off requests only')
        cap = body.get('max_tokens', 64)
        if type(cap) is not int or not 1 <= cap <= max_output:
            raise ValueError(f'max_tokens must be 1..{max_output}')
        messages = body.get('messages')
        if (not isinstance(messages, list) or len(messages) != 1 or
                not isinstance(messages[0], dict) or set(messages[0]) != {'role', 'content'} or
                messages[0]['role'] != 'user'):
            raise ValueError('one text user message required')
        text = messages[0]['content']
        image = None
        if isinstance(text, list):
            if not self.vision or len(text) != 2 or not all(isinstance(p, dict) for p in text):
                raise ValueError('vision requires one text and one image_url part on a vision server')
            parts = {p.get('type'): p for p in text if isinstance(p.get('type'), str)}
            if (set(parts) != {'text', 'image_url'} or set(parts['text']) != {'type', 'text'} or
                    set(parts['image_url']) != {'type', 'image_url'}):
                raise ValueError('expected one text and one image_url part')
            source = parts['image_url']['image_url']
            if not isinstance(source, dict) or set(source) != {'url'}:
                raise ValueError('expected image_url.url only')
            image = _image(source['url'], self.image_edge)
            text = parts['text']['text']
        if (not isinstance(text, str) or not text.strip() or len(text.encode()) > max_bytes or
                any(marker in text for marker in ('\x00', '<|', '<｜', '<image>', '<video>'))):
            raise ValueError('invalid, reserved or oversized user content')
        rendered = self.template.render(messages=messages, bos_token='<|begin_of_text|>',
                                        reasoning_effort=effort, current_date=None,
                                        add_generation_prompt=True)
        if image:
            count = image[0] * image[1] // 4
            if rendered.count('<|patch|>') != 1:
                raise ValueError('unexpected Glimmer image template')
            rendered = rendered.replace('<|patch|>', '<|image_start|>' + '<|patch|>' * count + '<|image_end|>')
        ids = self.tokenizer.encode(rendered, add_special_tokens=False).ids
        if image:
            block = [IMAGE_IDS[0]] + [IMAGE_IDS[1]] * count + [IMAGE_IDS[2]]
            first = ids.index(IMAGE_IDS[0])
            if ids[first:first + len(block)] != block or sum(i in IMAGE_IDS for i in ids) != len(block):
                raise ValueError('invalid image token layout')
        elif any(i in IMAGE_IDS for i in ids):
            raise ValueError('reserved image tokens')
        if not ids or ids[0] != 200000 or any(i < 0 or i >= 202048 for i in ids):
            raise ValueError('invalid Glimmer prompt')
        return ((ids, effort, image) if image else (ids, effort)), cap, False

    def content(self, ids):
        # The prompt ends with the assistant header. Return only a user-directed
        # message, never a truncated self/commentary channel as the answer.
        offset = 0
        while offset < len(ids):
            if ids[offset] == START:
                offset += 1
            try:
                boundary = ids.index(MESSAGE, offset)
            except ValueError:
                break
            recipient = self.tokenizer.decode(ids[offset:boundary], skip_special_tokens=False).strip()
            last = boundary + 1
            while last < len(ids) and ids[last] not in (*END, EOM, START):
                last += 1
            if recipient in ('to=user', 'assistant to=user'):
                return self.tokenizer.decode(ids[boundary + 1:last], skip_special_tokens=True)
            if last == len(ids) or ids[last] != EOM:
                break
            offset = last + 1
        return ''


class CheckpointError(Exception):
    """A completed control frame, not a failed native transport."""
    def __init__(self, status, message, checkpoint_id=None):
        super().__init__(message)
        self.status = status
        self.details = {'error': message}
        if checkpoint_id is not None:
            self.details.update(id=checkpoint_id, published=True, durability='unconfirmed')


class AdmissionError(ValueError):
    """Native refusal before START leaves the previous turn intact."""


class Handler(transport.Handler):
    model_id = MODEL
    engine_name = 'Glimmer'

    server: 'Server'

    def parse_prompt(self, body, max_bytes, max_output):
        # Delay image decompression until the shared transport owns the
        # single-flight slot. No mutable image state on the HTTP handler.
        if self.server.framing.vision:
            return body, None, False
        return self.server.framing.prompt(body, max_bytes, max_output)


    def do_GET(self):
        if not self.server.append or self.path == '/v1/models':
            return super().do_GET()
        self._session_request(False)

    def do_POST(self):
        if not self.server.append:
            return super().do_POST()
        self._session_request(True)

    def _session_request(self, post):
        # One trusted loopback owner. Do not accept browser cross-origin
        # mutations, file paths, or retry keys we cannot honor exactly once.
        host = self.headers.get('Host', '').split(':', 1)[0].lower()
        if host not in ('localhost', '127.0.0.1') or 'Origin' in self.headers:
            return self._send(403, {'error': 'local session only'})
        if 'Idempotency-Key' in self.headers or 'X-Salt-Session' in self.headers:
            return self._send(400, {'error': 'one live session; no replay or session selectors'})
        if not transport.LOCK.acquire(blocking=False):
            return self._send(429, {'error': 'Glimmer native engine busy'})
        self.streaming = self.disconnected = False
        try:
            if not self.server.available():
                return self._send(503, {'error': 'native engine unavailable'})
            if not post:
                if self.path == '/v1/session':
                    return self._send(200, self.server.control('STATUS'))
                if self.path == '/v1/kv-caches':
                    return self._send(200, self.server.catalog())
                return self._send(404, {'error': 'not found'})
            length = int(self.headers.get('Content-Length', '-1'))
            if (self.headers.get_content_type() != 'application/json' or 'Transfer-Encoding' in self.headers
                    or len(self.headers.get_all('Content-Length', [])) != 1
                    or not 0 < length <= self.server.body_limit):
                raise ValueError('expected bounded JSON body')
            self.connection.settimeout(15)
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('expected JSON object')
            if self.path == '/v1/chat/completions':
                stream = body.pop('stream', False)
                if not isinstance(stream, bool):
                    raise ValueError('stream must be boolean')
                result = self.server.complete(body, None, False, self._event if stream else None)
                if not stream:
                    return self._send(200, result)
                choice = result['choices'][0]
                self._event({}, choice['finish_reason'], usage=result['usage'],
                            x_salt={k: v for k, v in result['x_salt'].items()
                                    if k not in ('token_ids', 'prompt_ids')})
                self._data('[DONE]')
                return
            command = {'/v1/session/export': 'EXPORT', '/v1/session/reset': 'CLEAR',
                       '/v1/session/clear': 'CLEAR', '/v1/session/import': 'IMPORT'}.get(self.path)
            if not command:
                return self._send(404, {'error': 'not found'})
            if command == 'IMPORT':
                if set(body) != {'id'} or not valid_id(body['id']):
                    raise ValueError('expected a checkpoint id')
                command += ' ' + body['id']
            elif body:
                raise ValueError('expected an empty object')
            return self._send(200, self.server.control(command))
        except CheckpointError as exc:
            self._send(exc.status, exc.details)
        except (ValueError, UnicodeError, RecursionError) as exc:
            self._failure(400, str(exc))
        except (OSError, RuntimeError, subprocess.SubprocessError):
            self._failure(502, 'Glimmer session operation failed')
        finally:
            transport.LOCK.release()

    def _failure(self, status, message):
        if self.streaming:
            self._data(json.dumps({'error': {'message': message}}))
        else:
            self._send(status, {'error': message})

    def _data(self, data):
        if not self.disconnected:
            try:
                self.wfile.write(('data: ' + data + '\n\n').encode())
                self.wfile.flush()
            except OSError:
                # Finish draining the authoritative native turn even if the
                # listener has lost the client. Never replay it automatically.
                self.disconnected = True

    def _event(self, delta, finish=None, **extra):
        if not self.streaming:
            self.streaming = self.close_connection = True
            self.stream_id, self.created = f'chatcmpl-{time.time_ns()}', int(time.time())
            try:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Connection', 'close')
                self.end_headers()
            except OSError:
                self.disconnected = True
        self._data(json.dumps(dict(id=self.stream_id, object='chat.completion.chunk',
                                   created=self.created, model=MODEL, **extra,
                                   choices=[dict(index=0, delta=delta, finish_reason=finish)])))


EFFORTS = ('low', 'medium', 'high', 'xhigh')


def valid_id(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _int4_activation_rows(meta, prompt, work, *, pl30=False, start=0):
    # One QKV pack per prompt row even on the last layer. Only its O,
    # gate/up and down packs shrink. A marker never relaxes other profiles.
    expected = 52 * 4 * (prompt + work) + 1 + work
    ctr = meta.get('metal_graph', {})
    if 'last_row_prefill' in ctr:
        if not pl30 or ctr['last_row_prefill'] is not True:
            raise ValueError('invalid last-row PREFILL profile')
        tiles = (start % 512 + prompt + 511) // 512
        projections = meta['gpu']['prefill_projections']
        if type(projections) is not int or projections != (51 * 8 + 2) * tiles + 6 + 1:
            raise ValueError('invalid last-row PREFILL projections')
        expected -= 3 * (prompt - 1)
    return expected


class Server(transport.Server):
    """Use the shared HTTP handler with Glimmer frame deadlines and fatal retirement."""
    engine_name = 'Glimmer'

    def available(self):
        return (not self._retired and self.child.poll() is None and
                self.child.stdin is not None and not self.child.stdin.closed)

    def _read(self, timeout):
        stream = self.child.stdout
        if stream is None:
            raise RuntimeError("native output unavailable")
        # A readiness notification covers bytes, not a line. Read the fd
        # directly for both READY and RUN, with one deadline per frame.
        deadline = time.monotonic() + timeout
        data = bytearray()
        limit = 1 << 20
        while len(data) < limit:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
                raise RuntimeError(f"{self.engine_name} native deadline exceeded")
            chunk = os.read(stream.fileno(), min(65536, limit - len(data)))
            if not chunk:
                break
            data.extend(chunk)
            if b"\n" in chunk:
                if chunk.find(b"\n") != len(chunk) - 1:
                    raise RuntimeError(f"unexpected {self.engine_name} native frame")
                return bytes(data)
        raise RuntimeError(f"incomplete {self.engine_name} native response")

    def _close_child(self, *, abort=False):
        self._retired = True
        child = self.child
        if abort and child.poll() is None:
            child.terminate()
        try:
            if child.stdin is not None and not child.stdin.closed:
                try:
                    child.stdin.close()  # EOF drains the healthy native loop.
                except BrokenPipeError:
                    pass
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if not abort:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                        return
                    except subprocess.TimeoutExpired:
                        pass
                child.kill()
                child.wait(timeout=10)
        finally:
            if child.stdout is not None:
                child.stdout.close()

    def __init__(self, args):
        if (args.host not in ('localhost', '127.0.0.1') or args.model not in (None, MODEL) or
                not args.glimmer_package or not args.glimmer_runner):
            raise ValueError('Glimmer requires loopback, --glimmer-package and --glimmer-runner')
        workers = args.threads if args.threads is not None else 8
        gb = args.mem_limit_gb if args.mem_limit_gb is not None else 4
        if workers not in range(1, 9) or (gb not in range(2, 9) and gb not in (12, 20, 32)):
            raise ValueError('expected 1..8 workers and 2..8 decimal GB (Metal spread30: 12, resident: 20, long CUDA INT4: 32)')
        if os.getenv('SALT_TEXT_MANIFEST_DUMP') not in (None, '', '0'):
            raise ValueError('dense Glimmer manifests are not available')
        self._retired = False
        self.limit = int(gb) * 10**9
        self.request_timeout = 3600
        setting = os.getenv('SALT_GLIMMER_VISION', '0')
        if setting not in ('0', '1'):
            raise ValueError('SALT_GLIMMER_VISION must be 0 or 1')
        vision = setting == '1'
        self.body_limit = 131072 + (4 * ((IMAGE_BYTES + 2) // 3) if vision else 0)
        track = os.getenv('SALT_GLIMMER_QUANT', 'mlx4')
        if track not in ('mlx4', 'int4'):
            raise ValueError('SALT_GLIMMER_QUANT must be mlx4 or int4')
        self.int4 = int4 = track == 'int4'
        self.vision_backend = 'cpu-int4-int8' if int4 else 'cpu-bf16'
        setup = _package_module()
        runner = Path(args.glimmer_runner).resolve(strict=True)
        draft = os.getenv('SALT_GLIMMER_DFLASH2')
        mode = os.getenv('SALT_GLIMMER_SESSION', 'independent')
        self.append = mode == 'append'
        self.directory = None
        if mode not in ('independent', 'append') or (self.append and
                (not int4 or not draft or vision or gb not in (12, 32))):
            raise ValueError('append requires text-only INT4, DFlash2 and Metal PL30 or long resident CUDA')
        reader_keys = ('SALT_GLIMMER_TARGET_READERS', 'SALT_GLIMMER_DRAFT_READERS')
        reader_env = {k: os.environ[k] for k in reader_keys if k in os.environ}
        if any(v not in {str(i) for i in range(1, workers + 1)} for v in reader_env.values()):
            raise ValueError('Glimmer reader count must fit the worker budget')
        for key in ('SALT_GLIMMER_SPLIT_READ', 'SALT_GLIMMER_MAPPED'):
            if key in os.environ:
                if os.environ[key] not in ('0', '1'):
                    raise ValueError(f'{key} must be 0 or 1')
                reader_keys += (key,)
                reader_env[key] = os.environ[key]
        if all(reader_env.get(k) == '1' for k in ('SALT_GLIMMER_SPLIT_READ', 'SALT_GLIMMER_MAPPED')):
            raise ValueError('Glimmer mapped and split reads are independent controls')
        with contextlib.ExitStack() as stack:
            files, layout = stack.enter_context(setup.package(args.glimmer_package, vision=vision, int4=int4))
            self.framing = Framing(files, vision=vision)
            fds = tuple(files[name].fileno() for name in setup.SHARDS)
            if vision:
                fds += (files[setup.IMAGE_SHARD].fileno(),)
            if draft:
                side, offsets = stack.enter_context(setup.package(draft, draft=True, int4=int4))
                fds += (side['model.safetensors'].fileno(),)
                layout += offsets
            command = [str(runner), str(workers), str(int(gb)), *map(str, fds)]
            if vision:
                command.append('--vision')
            if int4:
                command.append('--int4')
            if self.append:
                path = Path(os.getenv('SALT_GLIMMER_KV_DIR', str(Path.home() / '.salt/glimmer-kv')))
                if not path.is_absolute():
                    raise ValueError('expected an absolute private checkpoint directory')
                path.mkdir(mode=0o700, parents=True, exist_ok=True)
                fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                stack.callback(os.close, fd)
                st = os.fstat(fd)
                if st.st_uid != os.geteuid() or st.st_mode & 0o077:
                    raise ValueError('Glimmer checkpoint directory must be private and owned by this user')
                # The package pins include tokenizer and template; never bind
                # host paths, addresses or a platform-specific binary hash.
                binding = json.dumps(['GLKV001', 'salt-fractional-bf16-split-v1',
                                      setup.INT4, setup.INT4_DRAFT], sort_keys=True,
                                     separators=(',', ':')).encode()
                command.extend(['--append', str(fd), hashlib.sha256(binding).hexdigest()])
                fds += (fd,)
                self.directory = os.dup(fd)
            try:
                self.child = subprocess.Popen(command,
                    pass_fds=fds, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    env={k: os.environ[k] for k in ('PATH', 'HOME', 'TMPDIR', 'LANG', *reader_keys) if k in os.environ})
            except BaseException:
                if self.directory is not None:
                    os.close(self.directory)
                raise
        try:
            if self.child.stdin is None:
                raise RuntimeError('Glimmer startup pipe unavailable')
            os.set_blocking(self.child.stdin.fileno(), False)
            deadline = time.monotonic() + (180 if gb == 32 else 60)
            self._write_native(layout, deadline)
            ready = self._read(deadline - time.monotonic()).split()
            if self.append and (not ready or ready.pop() != b'append-live-v1'):
                raise RuntimeError('append serving requires the live Glimmer runner, not a checker or legacy build')
            if vision and (not ready or ready.pop() != b'vision'):
                raise RuntimeError('Glimmer image encoder not engaged')
            if draft and (len(ready) != 11 or ready.pop() != b'dflash2'):
                raise RuntimeError('Glimmer assistant not engaged')
            # A nine-field frame is the original CPU-only runner.
            if len(ready) == 9:
                ready.append(b'cpu')
            bf16_attention = (int4 and gb == 32 and len(ready) == 10 and
                              ready[1] == b'glimmer-int4-bf16-attn-v1')
            signature = b'glimmer-int4-v1' if int4 else b'glimmer-mlx4'
            c99_bf16 = (int4 and len(ready) == 10 and ready[1] in (
                        b'glimmer-int4-bf16-c99-v1', b'glimmer-int4-bf16-split-v1')
                        and (ready[-1] in (b'cpu', b'cpu-resident', b'metal-graph')
                             or (gb == 32 and ready[-1] == b'cuda-resident')))
            if c99_bf16:
                signature = ready[1]
            elif bf16_attention:
                signature = b'glimmer-int4-bf16-attn-v1'
            profiles = ((b'cpu-resident', b'metal-resident', b'cuda-mixed-resident',
                         b'metal-graph', b'metal-graph-resident',
                         b'cuda-graph', b'cuda-resident') if int4
                        else (b'cuda-graph', b'cuda-resident'))
            if (len(ready) != 10 or ready[:2] != [b'READY', signature] or
                    ready[-1] not in (b'cpu', b'metal-mixed', b'cuda-mixed', *profiles)):
                raise RuntimeError('invalid Glimmer startup frame')
            long_cuda = gb == 32
            if (ready[-1].endswith(b'-resident') != (gb in (20, 32)) or
                    (long_cuda and (not int4 or ready[-1] != b'cuda-resident'))):
                raise RuntimeError('resident profile mismatch')
            if reader_env and ready[-1] != b'cuda-graph':
                raise RuntimeError('Glimmer reader controls require cuda-graph')
            context, batch, output, actual, cells, planned, kv = map(int, ready[2:9])
            metal_8k = (context == 8192 and ready[-1] == b'metal-graph' and
                        signature == b'glimmer-int4-bf16-split-v1')
            if gb == 12 and not (metal_8k and draft and 8 * 10**9 < planned):
                raise RuntimeError('12 GB requires the retained Metal 8K assistant build')
            expected_context = 1048576 if long_cuda else 8192 if metal_8k else 4096
            if ((context, batch, output, actual) != (expected_context, 512, 256, workers) or
                    not 0 < kv < planned < self.limit or not cells):
                raise RuntimeError('invalid Glimmer capacity')
            if int4 and ready[-1].startswith((b'metal', b'cuda')):
                self.vision_backend = ready[-1].decode('ascii').split('-')[0] + '-mixed-int4-int8'
            content_limit = 32768 if metal_8k else 16384
            if long_cuda:
                content_limit = 8 * 1024 * 1024
                self.body_limit += 6 * content_limit
                self.request_timeout = 7 * 24 * 3600
                self.framing.image_edge = 1792
            self.info = dict(native_pid=self.child.pid, backend=ready[9].decode('ascii'),
                             quant='meta-fractional-q4-g256-a8-v1' if int4 else 'mlx-affine-q4-g64',
                             source_revision=setup.INT4['revision'] if int4 else setup.REVISION,
                             workers=workers, cells=cells,
                             context_tokens=context, prefill_batch=batch, max_output_tokens=output,
                             max_content_bytes=content_limit, planned_bytes=planned, state_bytes=kv,
                             memory_limit_bytes=self.limit, independent_requests=True)
            if int4:
                if kv != 2 * (39 * 2560 * 256 * 2 + 13 * context * 8 * 20):
                    raise RuntimeError('invalid hybrid cache geometry')
                self.info.update(kv_format='global-fractional-q4-g32/local-bf16',
                                 arithmetic=('salt-fractional-bf16-split-v1' if signature == b'glimmer-int4-bf16-split-v1' else
                                             'salt-fractional-bf16-c99-v1' if c99_bf16 else
                                             'salt-fractional-bf16-attn-v1' if bf16_attention
                                             else 'salt-fractional-v1'))
            if draft:
                self.info.update(assistant='dflash2',
                                 assistant_revision=(setup.INT4_DRAFT if int4 else setup.DRAFT)['revision'])
            if vision:
                self.info.update(image_input={'backend': self.vision_backend, 'max_images': 1,
                    'formats': ['png', 'jpeg'], 'max_image_bytes': IMAGE_BYTES,
                    'max_pixels': IMAGE_PIXELS, 'max_encoder_edge': self.framing.image_edge,
                    'max_tokens': (self.framing.image_edge // 28) ** 2})
            if self.append:
                if self.info['arithmetic'] != 'salt-fractional-bf16-split-v1':
                    raise RuntimeError('incompatible session arithmetic')
                self.info.update(independent_requests=False, session_mode='append',
                                 streaming=True, checkpoint_format='GLKV001')
            ThreadingHTTPServer.__init__(self, (args.host, args.port), Handler)
        except BaseException:
            if self.directory is not None:
                os.close(self.directory)
                self.directory = None
            self._close_child(abort=True)
            raise

    def catalog(self):
        entries = []
        with os.scandir(self.directory) as files:
            for f in files:
                if valid_id(f.name) and f.is_file(follow_symlinks=False):
                    st = f.stat(follow_symlinks=False)
                    if st.st_nlink != 1 or st.st_uid != os.geteuid() or st.st_mode & 0o077:
                        continue
                    entries.append({'id': f.name, 'bytes': st.st_size})
                    if len(entries) == 1024:
                        break
        return {'object': 'list', 'data': entries, 'limit': 1024}

    def server_close(self):
        try:
            super().server_close()
        finally:
            if self.directory is not None:
                os.close(self.directory)
                self.directory = None

    def _write_native(self, data, deadline):
        # Nonblocking writes cannot strand bytes in a buffered flush on close.
        fd = self.child.stdin.fileno()
        remaining = memoryview(data)
        while remaining:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([], [fd], [], left)[1]:
                raise RuntimeError('native write deadline exceeded')
            try:
                n = os.write(fd, remaining)
            except BlockingIOError:
                continue
            if n <= 0:
                raise RuntimeError('native write made no progress')
            remaining = remaining[n:]

    def control(self, command, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + self.request_timeout
        try:
            self._write_native((command + '\n').encode('ascii'), deadline)
            line = self._read(deadline - time.monotonic())
            if line == b'REFUSED checkpoint\n':
                raise ValueError('checkpoint refused: export a committed turn; import a valid local id into an empty session')
            if line == b'ERROR checkpoint\n':
                raise CheckpointError(500, 'checkpoint storage operation failed')
            if command == 'EXPORT' and line == b'CONFLICT checkpoint\n':
                raise CheckpointError(409, 'checkpoint destination conflicts with the export')
            if command == 'EXPORT' and line.startswith(b'UNSYNCED checkpoint '):
                match = re.fullmatch(rb'UNSYNCED checkpoint ([0-9a-f]{64})\n', line)
                if not match:
                    raise RuntimeError('invalid checkpoint publication frame')
                raise CheckpointError(500, 'checkpoint visible; durability unconfirmed',
                                      match[1].decode('ascii'))
            data = json.loads(line)
            if (not 0 <= data['position'] < self.info['context_tokens'] or
                    not 0 <= data['turns'] <= data['position'] or
                    data['pending'] is not bool(data['turns']) or
                    not 0 <= data['effort'] < len(EFFORTS)):
                raise RuntimeError('invalid state frame')
            if command.startswith(('IMPORT ', 'EXPORT')):
                if (not valid_id(data['id']) or data['bytes'] <= 0 or
                        (command.startswith('IMPORT ') and command[7:] != data['id'])):
                    raise RuntimeError('invalid checkpoint frame')
            data['reasoning_effort'] = EFFORTS[data.pop('effort')]
            return dict(data, native_pid=self.child.pid, context_tokens=self.info['context_tokens'],
                        mode='append', format='GLKV001', phase='READY')
        except (OSError, RuntimeError, KeyError, TypeError, json.JSONDecodeError):
            self._close_child(abort=True)
            raise RuntimeError('invalid native session control')

    def _stream_result(self, cap, event, deadline):
        # os.read can return several TOK frames and the final COMMIT together.
        # The ordinary transport expects exactly one line, so drain this
        # request completely before releasing the single-flight lock.
        pending, tokens, sent = bytearray(), [], ''
        event({'role': 'assistant'})
        while True:
            while b'\n' not in pending:
                left = deadline - time.monotonic()
                fd = self.child.stdout.fileno()
                if left <= 0 or not select.select([fd], [], [], left)[0]:
                    raise RuntimeError('stream deadline exceeded')
                chunk = os.read(fd, 65536)
                if not chunk or len(pending) + len(chunk) > 1 << 20:
                    raise RuntimeError('invalid stream frame')
                pending.extend(chunk)
            line, _, pending = pending.partition(b'\n')
            if not line.startswith(b'TOK '):
                if pending or json.loads(line)['token_ids'] != tokens:
                    raise RuntimeError('stream disagrees with native result')
                return line, sent
            group = [int(t) for t in line.split()[1:]]
            if (not 1 <= len(group) <= 8 or len(tokens) + len(group) > cap or
                    any(not 0 <= t < 202048 for t in group)):
                raise RuntimeError('invalid target tokens')
            tokens.extend(group)
            # Reuse the exact recipient parser; never stream private channels
            # or a trailing partial Unicode character from a byte fallback.
            visible = self.framing.content(tokens).rstrip('\ufffd')
            if not visible.startswith(sent):
                raise RuntimeError('non-monotone token decode')
            if len(visible) > len(sent):
                event({'content': visible[len(sent):]})
                sent = visible

    def complete(self, prompt, cap, proof, event=None):
        deadline = time.monotonic() + self.request_timeout
        state = self.control('STATUS', deadline) if self.append else None
        if cap is None:
            if state and state['turns']:
                prompt.setdefault('reasoning_effort', state['reasoning_effort'])
            prompt, cap, proof = self.framing.prompt(prompt, self.info['max_content_bytes'],
                                                     self.info['max_output_tokens'])
        ids, effort = prompt[:2]
        image = prompt[2] if len(prompt) == 3 else None
        if state and state['turns']:
            if effort != state['reasoning_effort']:
                raise ValueError('reasoning effort is fixed by the first turn')
            # The pinned system header ends at the first EOT. The target
            # already owns its history, including non-user-directed tokens.
            ids = ids[ids.index(200008) + 1:]
            if not ids or ids[0] != START:
                raise ValueError('invalid Glimmer continuation header')
        if proof or len(ids) + cap > self.info['context_tokens']:
            raise ValueError('Glimmer request exceeds context or uses unsupported proof')
        if not self.available() or self.child.stdin is None:
            raise RuntimeError('Glimmer native engine unavailable')
        start = time.monotonic()
        try:
            frame = (f'IMAGE {len(ids)} {cap} {image[0]} {image[1]}' if image else f'RUN {len(ids)} {cap}')
            if state:
                frame = f'TURN {len(ids)} {cap} {EFFORTS.index(effort)} {int(event is not None)}'
                self._write_native((frame + '\n').encode('ascii'), deadline)
                ack = self._read(deadline - time.monotonic())
                if ack == b'REFUSED admission\n':
                    raise AdmissionError('insufficient context for pending token, turn and output cap')
                if ack != b'START\n':
                    raise RuntimeError('invalid native admission')
                frame = ''
            else:
                frame += '\n'
            self._write_native((frame + ' '.join(map(str, ids)) + '\n').encode('ascii'), deadline)
            if image:
                self._write_native(image[2], deadline)
            if event:
                raw, sent = self._stream_result(cap, event, deadline)
            else:
                raw, sent = self._read(deadline - time.monotonic()), ''
            if raw.startswith(b'FATAL '):
                raise RuntimeError(raw.decode('ascii').strip())
            meta = json.loads(raw)
            loaded, prompt_rows = 0, len(ids)
            if state:
                session = meta['session']
                loaded, prompt_rows = session['loaded_tokens'], session['prefill_tokens']
                if (loaded != state['position'] or session['turns'] != state['turns'] + 1 or
                        session['pending'] is not True or session['suffix_tokens'] != len(ids) or
                        session['synthetic_close'] != int(state['close_needed']) or
                        prompt_rows != len(ids) + int(state['pending']) + session['synthetic_close']):
                    raise ValueError('invalid native turn boundary')
                meta['kv_cache'] = dict(mode='live', loaded_tokens=loaded, saved_tokens=meta['position'])
            v = meta.get('vision')
            if image:
                if (not isinstance(v, dict) or v['backend'] != self.vision_backend or v['grid'] != list(image[:2]) or
                        v['first'] != ids.index(IMAGE_IDS[1]) or v['tokens'] != ids.count(IMAGE_IDS[1]) or
                        v['layers'] != 50 or v['weight_bytes'] != (1655198720 if self.int4 else 3843691520) or
                        not 0 < v['encoder_ns'] <= meta['prefill_ns']):
                    raise ValueError('invalid native image completion')
            elif v is not None:
                raise ValueError('unexpected image completion')
            tokens = meta['token_ids']
            reason = meta.pop('finish_reason')
            if (not isinstance(tokens, list) or not 1 <= len(tokens) <= cap or
                    any(type(t) is not int or not 0 <= t < 202048 for t in tokens) or
                    any(t in END for t in tokens[:-1]) or
                    reason != ('stop' if tokens[-1] in END else 'length') or
                    (reason == 'length' and len(tokens) != cap) or
                    meta['position'] != loaded + prompt_rows + len(tokens) - 1 or
                    not 0 < meta['resident_bytes'] < self.limit or
                    not 0 <= meta['peak_rss_bytes'] < self.limit):
                raise ValueError('response invariant failed')
            if self.int4:
                draft = meta.get('dflash2')
                if (draft is not None) != ('assistant' in self.info):
                    raise ValueError('INT4 assistant mismatch')
                work = draft['target_rows'] + draft['ordinary'] if draft else len(tokens) - 1
                walks = draft['blocks'] + draft['ordinary'] if draft else work
                gpu = self.info['backend'].startswith(('metal', 'cuda'))
                graph = self.info['backend'] in ('cuda-graph', 'cuda-resident')
                draft_gpu = draft['assistant_projections'] if gpu and draft else 0
                metal_graph = self.info['backend'] in ('metal-graph', 'metal-graph-resident')
                if metal_graph:
                    ctr = meta['metal_graph']
                    drafts = draft['blocks'] if draft else 0
                    rolling = self.info['backend'] == 'metal-graph'
                    fences = [1, walks, drafts * (2 if rolling else 1)]
                    layers = [52, 52 * walks, 5 * drafts]
                    banks = sum(layers) if rolling else 0
                    if 'draft_retention' in meta:
                        kept = meta['draft_retention']['layers']
                        if (not rolling or not draft or type(kept) is not int or not 1 <= kept <= 5 or
                                (kept == 5 and (meta['draft_retention']['bytes'] != 1539399680 or
                                                meta['draft_walk']['bytes'] != 0 or
                                                meta['draft_walk']['wait_ns'] != 0 or
                                                draft['streamed_q4_bytes'] != 0)) or
                                meta['draft_walk']['layers'] != drafts * (5 - kept)):
                            raise ValueError('invalid Metal draft rotation count')
                        banks -= drafts * kept
                    spread30 = self.limit == 12 * 10**9
                    if spread30 and ('target_retention' not in meta or
                                     meta.get('draft_retention', {}).get('layers') != 4):
                        raise ValueError('invalid Metal spread30 profile')
                    if 'target_retention' in meta:
                        fixed = meta['target_retention']
                        rotation = meta['rotation']
                        if (not rolling or not isinstance(fixed, dict) or
                                type(fixed['load_ns']) is not int or fixed['load_ns'] < 0 or
                                rotation['bank_bytes'] != 249520128):
                            raise ValueError('invalid Metal target retention')
                        if 'layers' in fixed:
                            placement = (fixed['layers'], fixed.get('order'), rotation['banks'])
                            allowed = (([8, 17, 26, 35, 44], 'sequence', 7),
                                       ([5, 11, 16, 21, 26, 31, 36, 41, 47], 'bank-first', 3))
                            if spread30:
                                allowed = (([3, 5, 6, 8, 10, 11, 13, 15, 16, 18, 19, 21, 23, 24, 26,
                                             28, 29, 31, 33, 34, 36, 37, 39, 41, 42, 44, 46, 47, 49, 50],
                                            'sequence', 3),
                                           ([0, 2, 4, 6, 7, 9, 11, 12, 14, 16, 18, 19, 21, 23, 25,
                                             26, 28, 30, 32, 33, 35, 37, 38, 40, 42, 44, 45, 47, 49, 51],
                                            'sequence', 3))
                            if (placement not in allowed or
                                    any(type(i) is not int for i in fixed['layers']) or
                                    'first' in fixed or 'last' in fixed):
                                raise ValueError('invalid Metal distributed retention')
                            count = len(fixed['layers'])
                        else:
                            if spread30 or (fixed['first'], fixed['last'], rotation['banks']) != (3, 11, 3):
                                raise ValueError('invalid Metal target range')
                            count = fixed['last'] - fixed['first'] + 1
                        size = rotation['bank_bytes']
                        if (fixed['bytes'] != count * size or fixed['visits'] != [count, count * walks] or
                                any(rotation[phase + '_loads'] != (52 - count) * passes or
                                    rotation[phase + '_bytes'] != (52 - count) * passes * size
                                    for phase, passes in (('prefill', 1), ('decode', walks)))):
                            raise ValueError('invalid Metal target delivery')
                        banks -= count * (1 + walks)
                    widths = 8 if draft else 1
                    if 'target_tree' in meta:
                        tree = meta['target_tree']
                        if (not rolling or not draft or not isinstance(tree, dict) or
                                any(type(tree[k]) is not int for k in
                                    ('budget', 'depth', 'blocks', 'side_blocks', 'side_rows', 'extra_rows'))):
                            raise ValueError('invalid Metal target tree')
                        tails = drafts - tree['blocks']
                        linear = draft['target_rows'] - tree['budget'] * tree['blocks']
                        if (not 11 <= tree['budget'] <= 16 or tree['depth'] != 8 or
                                not 0 <= tree['side_blocks'] <= tree['blocks'] <= drafts or
                                not tree['side_blocks'] <= tree['side_rows'] <= 7 * tree['side_blocks'] or
                                tree['extra_rows'] != (tree['budget'] - 8) * tree['blocks'] or
                                tree['side_rows'] > tree['extra_rows'] or
                                not 2 * tails <= linear <= 8 * tails or
                                (tree['blocks'] and draft['max_width'] != tree['budget']) or
                                ctr['widths'] != 9):
                            raise ValueError('invalid Metal tree counts')
                        widths = 9  # eight linear recordings and one tree
                    if (ctr['widths'] not in (0, widths) or
                            ctr['replays'] != (walks if ctr['widths'] else 0) or
                            ctr['submissions'] != fences or ctr['syncs'] != fences or
                            ctr['layers'] != layers or ctr['ready'] != banks or ctr['released'] != banks or
                            ctr['draft_panels'] != draft_gpu - drafts * 10 or
                            meta['gpu']['prefill_waves'] != 1 or meta['gpu']['decode_waves'] != walks or
                            (len(ids) >= 3 and not (ctr['mpp_i8'] or ctr.get('register_i8')))):
                        raise ValueError('INT4 Metal completion mismatch')
                if gpu and draft and not graph and not metal_graph:
                    draft_gpu -= 10 * draft['blocks']
                # Long CUDA walks in 4K chunks. Metal walks the whole prompt
                # once, using B512 operator tiles even for the 8K profile.
                passes = (prompt_rows + 4095) // 4096 if graph else 1
                if graph:
                    ctr = meta['cuda_graph']
                    drafts = draft['blocks'] if draft else 0
                    fences = drafts * (2 if self.info['backend'] == 'cuda-graph' else 1)
                    if (ctr['launches'] != walks or ctr['syncs'] != [passes, walks, fences] or
                            ctr['layers'] != [52 * passes, 52 * walks, 5 * drafts] or
                            meta['gpu']['prefill_waves'] != passes):
                        raise ValueError('INT4 CUDA graph completion mismatch')
                # Long CUDA also executes the patch and three BF16 merger projections.
                vision_jobs = 304 if self.info['context_tokens'] == 1048576 else 300
                last_row_profile = (metal_graph and rolling and spread30 and
                                    self.info['context_tokens'] == 8192 and
                                    self.info['prefill_batch'] == 512 and
                                    fixed.get('layers', [])[-1:] == [51] and
                                    meta.get('target_advice_first_stream') == 16 and
                                    ctr.get('split_exp') is True and 'target_file_views' not in meta)
                activation_rows = _int4_activation_rows(meta, prompt_rows, work, pl30=last_row_profile, start=loaded)
                if (meta['int4'] != {'global_q4_rows': 13 * (prompt_rows + work),
                                     'gpu_vision_projections': vision_jobs if gpu and image else 0,
                                     'gpu_draft_projections': draft_gpu,
                                     'local_bf16_rows': 39 * (prompt_rows + work),
                                     'activation_rows': activation_rows,
                                     'layers': 52 * (passes + walks)}):
                    raise ValueError('INT4 execution mismatch')
            content = self.framing.content(tokens)
            if event:
                if not content.startswith(sent):
                    raise RuntimeError('invalid stream finalization')
                if content != sent:
                    event({'content': content[len(sent):]})
        except AdmissionError:
            raise
        except (OSError, RuntimeError, TypeError, AttributeError, KeyError, ValueError) as exc:
            self._close_child(abort=True)
            raise RuntimeError(f'Glimmer native completion failed: {exc}') from exc
        meta.update(self.info, prompt_ids=ids, reasoning_effort=effort, sampler='greedy',
                    http_native_wall_s=time.monotonic() - start)
        return {'id': f'chatcmpl-{time.time_ns()}', 'object': 'chat.completion',
                'created': int(time.time()), 'model': MODEL,
                'choices': [{'index': 0, 'finish_reason': reason,
                             'message': {'role': 'assistant', 'content': content}}],
                'usage': {'prompt_tokens': loaded + prompt_rows, 'completion_tokens': len(tokens),
                          'total_tokens': loaded + prompt_rows + len(tokens)}, 'x_salt': meta}


def serve_from_args(args):
    with Server(args) as server:
        def stop(signum, frame):
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, stop)
        print(f'[glimmer] {args.host}:{args.port} {server.info}', flush=True)
        server.serve_forever()
    return 0
