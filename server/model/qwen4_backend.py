"""Persistent, bounded Qwen4 text inference through the normal Salt API."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen4-35b-a3b"

LOCK = threading.Lock()


def _setup_module():
    spec = importlib.util.spec_from_file_location(
        "qwen4_setup", ROOT / "models/qwen4-35b-a3b/setup.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Qwen4 source authentication module is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prompt(body, max_bytes=100, max_output=16):
    if not isinstance(body, dict) or body.get("model", MODEL) != MODEL or \
            body.get("stream", False) is not False or body.get("temperature", 0) != 0:
        raise ValueError("only greedy, nonstreaming Qwen4 text is admitted")
    messages = body.get("messages")
    if not isinstance(messages, list) or len(messages) != 1 or \
            not isinstance(messages[0], dict) or \
            set(messages[0]) != {"role", "content"} or \
            messages[0]["role"] != "user" or \
            not isinstance(messages[0]["content"], str):
        raise ValueError("one text user message required")
    content = messages[0]["content"]
    if not content or "\x00" in content or len(content.encode("utf-8")) > max_bytes or \
            any(tag in content for tag in ("<|", "|>", "<think>", "</think>")):
        raise ValueError("invalid or oversized text content")
    cap = body.get("max_tokens", 8)
    if type(cap) is not int or not 1 <= cap <= max_output:
        raise ValueError(f"max_tokens must be 1..{max_output}")
    proof = body.get("salt_proof_state", False)
    if type(proof) is not bool:
        raise ValueError("salt_proof_state must be boolean")
    # Pinned bin's text-only Jinja branch, with generation prompt enabled.
    return ("<|im_start|>user\n" + content +
            "<|im_end|>\n<|im_start|>assistant\n<think></think>"), cap, proof


class Handler(BaseHTTPRequestHandler):
    server: Server
    model_id = MODEL
    engine_name = "Qwen4"

    def parse_prompt(self, body, max_bytes, max_output):
        return _prompt(body, max_bytes, max_output)

    def _send(self, status, payload):
        raw = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/v1/models":
            if not self.server.available():
                self._send(503, {"error": "native engine terminated"})
                return
            self._send(200, {"object": "list", "data": [
                {"id": self.model_id, "object": "model", "owned_by": "salt",
                 "x_salt": self.server.info}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 < length <= self.server.body_limit:
                raise ValueError("request length refused")
            info = self.server.info
            prompt, cap, proof = self.parse_prompt(
                json.loads(self.rfile.read(length)), info["max_content_bytes"], info["max_output_tokens"])
            if proof and info["backend"] == "cuda-device":
                raise ValueError("GB10 live builds do not include proof mode")
        except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
            self._send(400, {"error": str(exc)})
            return
        if not LOCK.acquire(blocking=False):
            self._send(429, {"error": f"{self.engine_name} native engine busy"})
            return
        try:
            result = self.server.complete(prompt, cap, proof)
            self._send(200, result)
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            self._send(502, {"error": str(exc)})
        finally:
            LOCK.release()


class Server(ThreadingHTTPServer):
    def __init__(self, args):
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Qwen4 binds loopback only")
        residency = os.environ.get("QWEN4_RESIDENCY")
        cuda = residency in ("full", "seats64")
        limits = (36,) if residency == "full" else (6,) if cuda else range(3, 9)
        if args.mem_limit_gb not in limits or not args.qwen4_bin or not args.qwen4_runner:
            raise ValueError(f"Qwen4 requires --mem-limit-gb in {list(limits)}, --qwen4-bin and --qwen4-runner")
        self.limit = int(args.mem_limit_gb) * 1_000_000_000
        self.bin = Path(args.qwen4_bin).absolute()
        self.receipt = Path(str(self.bin) + ".auth.json")
        requested = os.environ.get("SALT_QWEN4_ASSISTANT")
        mode = requested or "off"
        if mode not in ("off", "mtp", "dflash"):
            raise ValueError("invalid Qwen4 assistant")
        if cuda and mode != "off":
            raise ValueError("GB10 X1 requires assistants off")
        runner = Path(args.qwen4_runner)
        if mode != "off":
            runner = runner.with_name(runner.name + "-" + mode)
        self.runner = runner.resolve(strict=True)
        self.setup = _setup_module()
        if not self.runner.is_file():
            raise ValueError("missing Qwen4 native runner")
        if args.host == "::1":
            self.address_family = socket.AF_INET6
        side = None
        fd = self.setup.open_authenticated_fd(self.bin, self.receipt)
        try:
            env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR",
                   "SALT_TEXT_MANIFEST_DUMP", "QWEN4_RESIDENCY", "QWEN4_EXPERT_SPACE") if k in os.environ}
            command = [str(self.runner), str(fd), str(self.limit)]
            # The bounded GB10 binary retains the original DFlash layout
            # even in X1. Authenticate the sidecar on this host; no drafting.
            sidecar = "dflash" if residency == "seats64" else mode
            if sidecar != "off":
                directory = Path(os.environ.get("QWEN4_ASSISTANT_DIR", self.bin.parent))
                side = self.setup.open_assistant_fd(directory, sidecar)
                command.append(str(side))
            self.child = subprocess.Popen(
                command, env=env, pass_fds=(fd,) if side is None else (fd, side),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        finally:
            os.close(fd)
            if side is not None:
                os.close(side)
        try:
            ready = self._read(90).split()
            effective = "off"
            if ready and ready[-1].startswith(b"assistant="):
                effective = ready.pop().decode("ascii").split("=", 1)[1]
            # Legacy explicit history builds are not a trained assistant.
            if effective != mode and not (requested is None and effective == "history"):
                raise RuntimeError("Qwen4 native assistant mismatch")
            backend = "cpu"
            if ready and ready[-1] == b"metal-mixed":
                backend = ready.pop().decode("ascii")
            context, output = None, 16
            content = 100  # Legacy runners allow only 256 bytes including framing.
            self.body_limit = 8192
            if cuda:
                if len(ready) != (9 if residency == "full" else 15) or ready[5] != b"cuda-device":
                    raise RuntimeError("invalid GB10 residency announcement")
                backend = "cuda-device"
                allocated, nodes, weight = map(int, ready[6:9])
                details = ready[9:]
                ready = ready[:5]
                context, output, content = 2048, 512, 7168
                self.body_limit = 6 * content + 8192
            elif ready and ready[-1].startswith(b"capacity="):
                context, output, size = map(int, ready.pop()[9:].split(b":"))
                if not (1 <= output <= min(1024, context) and context <= 17408
                        and 128 < size <= 131072):
                    raise RuntimeError("invalid Qwen4 native capacity")
                content = size - 128  # reserve the native chat template
                self.body_limit = 6 * size + 8192
            elif mode != "off" and (backend != "metal-mixed" or args.mem_limit_gb != 6):
                raise RuntimeError("legacy Qwen4 assistant requires Metal at 6 GB")
            if len(ready) != 5 or ready[0] != b"READY":
                raise RuntimeError(f"Qwen4 startup refused: {ready[:2]}")
            planned, arena, state, cells = map(int, ready[1:])
            if not 0 < arena + state < planned <= self.limit or not cells:
                raise RuntimeError("invalid Qwen4 startup ledger")
            self.request_timeout = 3600 if context and context > 5120 else 900
            self.info = {"native_pid": self.child.pid, "backend": backend,
                         "assistant": effective, "context_tokens": context,
                         "max_output_tokens": output, "max_content_bytes": content,
                         "planned_bytes": planned, "expert_arena_bytes": arena,
                         "state_bytes": state, "cells": cells,
                         "memory_limit_bytes": self.limit, "independent_requests": True}
            if cuda:
                if not (0 < weight + state < allocated < planned < self.limit and nodes > cells):
                    raise RuntimeError("invalid CUDA ownership receipt")
                if residency == "full":
                    self.info.update(device_bytes=allocated, device_weights=weight, graph_nodes=nodes)
                else:
                    mapped, seats, retained, spill, parse_peak, runtime_plan = map(int, details)
                    if not (arena < mapped < allocated and max(parse_peak, runtime_plan) == planned):
                        raise RuntimeError("invalid bounded allocation receipt")
                    self.info.update(combined_bytes=allocated, weight_bytes=weight, graph_nodes=nodes,
                                     cuda_malloc_bytes=allocated - mapped, mapped_host_bytes=mapped,
                                     seats=seats, retained_layers=retained, spill_bytes=spill,
                                     tokenizer_peak_plan=parse_peak, runtime_plan=runtime_plan)
            super().__init__((args.host, args.port), Handler)
        except BaseException:
            self._close_child()
            raise

    def available(self):
        return self.child.poll() is None

    def _read(self, timeout):
        stream = self.child.stdout
        if stream is None:
            raise RuntimeError("native output unavailable")
        if not select.select([stream], [], [], timeout)[0]:
            self.child.terminate()
            raise RuntimeError("Qwen4 native deadline exceeded")
        line = stream.readline(1 << 20)
        if not line.endswith(b"\n"):
            raise RuntimeError("incomplete Qwen4 native response")
        return line

    def _close_child(self):
        child = self.child
        if child.stdin is not None and not child.stdin.closed:
            try:
                child.stdin.close()  # EOF drains the native loop.
            except BrokenPipeError:
                pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.terminate()
            child.wait(timeout=10)
        if child.stdout is not None:
            child.stdout.close()

    def server_close(self):
        super().server_close()
        self._close_child()

    def complete(self, prompt, cap, proof):
        payload = prompt.encode("utf-8")
        start = time.monotonic()
        if self.child.poll() is not None or self.child.stdin is None:
            raise RuntimeError("Qwen4 engine unavailable")
        self.child.stdin.write(f"RUN {cap} {int(proof)} {len(payload)}\n".encode() + payload)
        self.child.stdin.flush()
        raw = self._read(self.request_timeout)
        if raw == b"REFUSED context\n":
            raise ValueError("Qwen4 prompt plus output exceeds native capacity")
        if raw.startswith(b"FATAL "):
            raise RuntimeError(raw.decode("ascii").strip())
        try:
            meta = json.loads(raw)
            text = bytes.fromhex(meta.pop("text_hex")).decode("utf-8", errors="replace")
            reason = meta.pop("finish_reason")
            n, count = len(meta["prompt_ids"]), len(meta["token_ids"])
            if (reason not in ("stop", "length") or not 1 <= count <= cap or
                    not n or meta["position"] != n + count - 1 or
                    not 0 < meta["resident_bytes"] < self.limit or
                    meta["peak_rss_bytes"] >= self.limit or
                    not 0 < meta["application_bytes"] < self.limit or
                    meta["peak_application_bytes"] >= self.limit or
                    (proof and len(bytes.fromhex(meta["state_sha256"])) != 32)):
                raise ValueError("response invariant failed")
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise RuntimeError("invalid native completion") from exc
        meta.update(self.info, http_native_wall_s=time.monotonic() - start)
        return {"id": f"chatcmpl-{time.time_ns()}", "object": "chat.completion",
                "created": int(time.time()), "model": MODEL,
                "choices": [{"index": 0, "finish_reason": reason,
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": n, "completion_tokens": count,
                          "total_tokens": n + count}, "x_salt": meta}


def serve_from_args(args):
    with Server(args) as server:
        def stop(signum, frame):
            raise SystemExit(0)

        signal.signal(signal.SIGTERM, stop)
        print(f"[qwen4-serve] {args.host}:{args.port} {server.info}", flush=True)
        server.serve_forever()
    return 0
