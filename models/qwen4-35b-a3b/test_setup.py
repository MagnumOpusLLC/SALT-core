#!/usr/bin/env python3
"""Small offline source-identity test; never fetches or loads model weights."""
import contextlib
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

module_path = Path(__file__).with_name("setup.py")
spec = importlib.util.spec_from_file_location("qwen4_setup", module_path)
assert spec is not None and spec.loader is not None
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)

shard = b"small LFS shard"
metadata = b'{"name":"test"}'
git_blob = hashlib.sha1(f"blob {len(metadata)}\0".encode() + metadata).hexdigest()
original = setup.__dict__["FILES"]
setup.__dict__["FILES"] = {
    "shard.safetensors": (len(shard), hashlib.sha256(shard).hexdigest()),
    "metadata.json": (len(metadata), git_blob),
}


def make_bin(path, payloads):
    data = bytearray(setup.PREFIX)
    entries = {}
    for name, payload in payloads.items():
        entries[name] = {"offset": len(data), "size": len(payload),
                         "source_oid": setup.FILES[name][1],
                         "sha256": hashlib.sha256(payload).hexdigest()}
        data.extend(payload)
    offset = len(data)
    directory = setup.package_directory(entries, {"schema": setup.SCHEMA,
                                                    "repository": setup.REPO,
                                                    "revision": setup.REVISION})
    data.extend(directory)
    data[:setup.HEADER.size] = setup.HEADER.pack(setup.MAGIC, offset,
                                                  len(directory), len(data))
    path.write_bytes(data)


try:
    with tempfile.TemporaryDirectory(prefix="qwen4-bin-verify-") as folder:
        path = Path(folder) / "model.bin"
        receipt_path = Path(folder) / "model.auth.json"
        with contextlib.redirect_stdout(io.StringIO()):
            make_bin(path, {"shard.safetensors": shard, "metadata.json": metadata})
            setup.verify(path, full=True)
            receipt = setup.authenticate(path, receipt_path)
            assert stat.S_IMODE(receipt_path.stat().st_mode) == 0o600
            assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
            setup.open_authenticated(path, receipt_path)
            os.chmod(receipt_path, 0o644)
            try:
                setup.open_authenticated(path, receipt_path)
            except ValueError as error:
                assert "unsafe Qwen4 authentication receipt" in str(error)
            else:
                raise AssertionError("unsafe receipt permissions accepted")
            os.chmod(receipt_path, 0o600)
            alias = Path(folder) / "receipt-link.json"
            alias.symlink_to(receipt_path)
            try:
                setup.open_authenticated(path, alias)
            except OSError:
                pass
            else:
                raise AssertionError("symlinked receipt accepted")
            fd = setup.open_authenticated_fd(path, receipt_path)
            try:
                inode = os.fstat(fd).st_ino
                assert os.pread(fd, len(shard), setup.PREFIX) == shard
                replacement = Path(folder) / "replacement.bin"
                make_bin(replacement, {"shard.safetensors": shard,
                                       "metadata.json": metadata})
                os.replace(replacement, path)
                assert os.fstat(fd).st_ino == inode
                assert path.stat().st_ino != inode
                assert os.pread(fd, len(shard), setup.PREFIX) == shard
                try:
                    setup.open_authenticated_fd(path, receipt_path)
                except ValueError as error:
                    assert "Qwen4 authenticated bin identity drift" in str(error)
                else:
                    raise AssertionError("replacement bin accepted by old receipt")
            finally:
                os.close(fd)
            # The bin's mutable directory cannot bless altered LFS payload bytes.
            make_bin(path, {"shard.safetensors": b"small LFS shars", "metadata.json": metadata})
            setup.verify(path, full=False)  # Structural check is not authentication.
            try:
                setup.open_authenticated(path, receipt_path)
            except ValueError as error:
                assert "Qwen4 authenticated bin identity drift" in str(error)
            else:
                raise AssertionError("changed bin accepted by old receipt")
            try:
                setup.verify(path, full=True)
            except ValueError as error:
                assert "bin source identity mismatch: shard.safetensors" in str(error)
            else:
                raise AssertionError("tampered LFS payload accepted")
            # Git-blob SHA1 is size-prefixed; recomputing the bin SHA256 does not help.
            make_bin(path, {"shard.safetensors": shard, "metadata.json": b'{"name":"tezt"}'})
            try:
                setup.verify(path, full=True)
            except ValueError as error:
                assert "bin source identity mismatch: metadata.json" in str(error)
            else:
                raise AssertionError("tampered Git-blob payload accepted")
        if len(sys.argv) == 2:
            tokenizer = (b'{"model":{"type":"BPE","vocab":{"h":0,"i":1,"hi":2},'
                         b'"merges":["h i"]},"added_tokens":[]}')
            payloads = {name: tokenizer if name == "tokenizer.json" else b"x"
                        for name in original}
            setup.__dict__["FILES"] = {name: (len(payload), hashlib.sha256(payload).hexdigest())
                                       for name, payload in payloads.items()}
            class Source(io.BytesIO):
                def __init__(self, data, size, offset=0):
                    super().__init__(data)
                    self.status = 206 if offset else 200
                    self.headers = {"Content-Length": str(len(data) if offset else size),
                                    "Content-Range": f"bytes {offset}-{size-1}/{size}" if offset else None}

            interrupted = set()
            def open_source(request, timeout):
                assert timeout == 180
                name = request.full_url.rsplit("/", 1)[-1]
                data = payloads[name]
                if request.headers.get("Range"):
                    offset = int(request.headers["Range"].split("=")[1].split("-")[0])
                    return Source(data[offset:], len(data), offset)
                if name == "tokenizer.json" and name not in interrupted:
                    interrupted.add(name)
                    return Source(data[:3], len(data))
                return Source(data, len(data))

            assembled = Path(folder) / "assembled.bin"
            evidence = {"schema": setup.SCHEMA, "repository": setup.REPO,
                        "revision": setup.REVISION, "tensor_count": 2604,
                        "quantization": {"bits": 4}}
            with mock.patch.object(setup, "RESERVE", 0), \
                 mock.patch.object(setup.urllib.request, "urlopen", side_effect=open_source):
                try:
                    with mock.patch.object(setup.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
                        setup.build(Path(folder) / "rejected.bin", evidence)
                except ValueError as error:
                    assert "disk admission failed" in str(error)
                else:
                    raise AssertionError("insufficient disk admitted")
                setup.build(assembled, evidence)
            assert interrupted == {"tokenizer.json"}
            assembled_receipt = Path(folder) / "assembled.auth.json"
            setup.authenticate(assembled, assembled_receipt)
            assembled_fd = setup.open_authenticated_fd(assembled, assembled_receipt)
            try:
                native = subprocess.run([sys.argv[1], "--fd", str(assembled_fd)],
                                        pass_fds=(assembled_fd,), capture_output=True,
                                        text=True, check=True)
                assert "PASS (not model inference)" in native.stdout
            finally:
                os.close(assembled_fd)
            print("qwen4 bounded build -> authenticated native C99 bin: PASS (synthetic fixture)")
            make_bin(path, payloads)
            setup.authenticate(path, receipt_path)
            fd = setup.open_authenticated_fd(path, receipt_path)
            try:
                replacement = Path(folder) / "replacement.bin"
                make_bin(replacement, payloads)
                os.replace(replacement, path)
                assert os.fstat(fd).st_ino != path.stat().st_ino
                child = subprocess.run([sys.argv[1], "--fd", str(fd)], pass_fds=(fd,),
                                       capture_output=True, text=True, check=True)
                assert "PASS (not model inference)" in child.stdout
                try:
                    setup.open_authenticated_fd(path, receipt_path)
                except ValueError as error:
                    assert "Qwen4 authenticated bin identity drift" in str(error)
                else:
                    raise AssertionError("native handoff reopened replacement path")
            finally:
                os.close(fd)
            print("qwen4 authenticated FD -> native C99 tokenizer: PASS (synthetic fixture)")
        elif len(sys.argv) != 1:
            raise SystemExit("usage: test_setup.py [compiled-test_bin]")
    print("qwen4 one-bin pinned source/receipt verification: PASS (synthetic fixture)")
finally:
    setup.__dict__["FILES"] = original
