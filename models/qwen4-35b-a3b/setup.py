#!/usr/bin/env python3
"""Assemble pinned MLX affine-Q4 source bytes into one authenticated bin.

No conversion/requantization or duplicate local source download. The bin embeds
all original shard bytes, their headers, and text tokenizer/config assets.
It is a source package, NOT a qualified Qwen4 C99 inference implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import tempfile
import urllib.error
import urllib.request

REPO = "mlx-community/Qwen4-35B-A3B-4bit"
REVISION = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
SCHEMA = "salt.qwen4-35b-a3b.affine-q4.bin.v1"
AUTH_SCHEMA = "salt.qwen4-35b-a3b.affine-q4.auth.v1"
MAGIC = b"SALTQ4B1"
HEADER = struct.Struct("<8sQQQ")  # magic, directory offset, directory length, total size
PREFIX = 4096
CHUNK = 1024 * 1024
RESERVE = 10_000_000_000  # free bytes retained after the one-bin build
SHARDS = tuple(f"model-{i:05d}-of-00007.safetensors" for i in range(1, 8))
# (source bytes, published Git-LFS SHA256 or Git-blob SHA1). Pin all inputs.
FILES = {
    SHARDS[0]: (4840536296, "5e92b2bce2d6d16b1109e88368a5a9719742e28a30ff00ebe3d8fa8715ffaa46"),
    SHARDS[1]: (5040107375, "6394247eb54b945dd0d29cd29fc77a26573575d419c73c8b8075d63b89e89cbd"),
    SHARDS[2]: (5309039490, "677267e5808516df50aacf7ea9b388156901aac6b70c77a781708c6fe4c421bd"),
    SHARDS[3]: (5269865294, "cab1e494c925968c31be7502034576f4046c26e71fc23ee6f59a40063317c229"),
    SHARDS[4]: (5266925558, "cce33105d02b5ce64e8d4d45ddda0e90c760be25c1c683255510d903691ba8c2"),
    SHARDS[5]: (5360164735, "27fecdee1a97dc43e943c2541e0989b3e23c1c977df691f3a7332986e0ce62bc"),
    SHARDS[6]: (1068319037, "dc74cdf43a2e5f072801154001fe05b290117a73d8d6def012bfe8b3ade488a3"),
    "config.json": (4765, "5db7f48126571555a513fc3a2b60a577ca0d0027"),
    "generation_config.json": (201, "8fd7f7dbbded6006f8dd45e83fca0bafe48f4a04"),
    "model.safetensors.index.json": (251324, "2ce82d6978e082662316ee581408b9d5ef6b5077"),
    "tokenizer.json": (13305274, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
    "tokenizer_config.json": (8645, "3d4cff7c4b6ccdd4b1eecebdd23568b6508997ca"),
    "chat_template.jinja": (11897, "b197b4ac286fe3d94b5958305738eb4467f7fd0c"),
    "merges.txt": (3600846, "082fa0b34cdf962184f3a67d538477c5dc2ee7d8"),
    "vocab.json": (6970804, "c36b3f76fb349636411f482a284d25df1bf7fdd1"),
}


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def url_for(name):
    if name not in FILES:
        raise ValueError("unadmitted source name")
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"


def source_digest(name):
    size, oid = FILES[name]
    if len(oid) == 64:
        return hashlib.sha256(), oid
    if len(oid) != 40:
        raise ValueError("invalid pinned Git object id")
    digest = hashlib.sha1()
    digest.update(f"blob {size}\0".encode())
    return digest, oid


def read_small(name):
    size, _ = FILES[name]
    if size > 20_000_000:
        raise ValueError("not a small metadata object")
    with urllib.request.urlopen(url_for(name), timeout=90) as response:
        data = response.read(size + 1)
    digest, expected = source_digest(name)
    digest.update(data)
    if len(data) != size or digest.hexdigest() != expected:
        raise ValueError(f"source identity mismatch: {name}")
    return data


def shard_header(name):
    size, _ = FILES[name]
    req = urllib.request.Request(url_for(name), headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req, timeout=90) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes 0-7/{size}":
            raise ValueError(f"range refusal: {name}")
        raw = response.read(9)
    if len(raw) != 8:
        raise ValueError(f"short prefix: {name}")
    n, = struct.unpack("<Q", raw)
    if not 2 <= n <= 16 * CHUNK or n + 8 >= size:
        raise ValueError(f"invalid shard header: {name}")
    req = urllib.request.Request(url_for(name), headers={"Range": f"bytes=8-{7+n}"})
    with urllib.request.urlopen(req, timeout=90) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes 8-{7+n}/{size}":
            raise ValueError(f"header range refusal: {name}")
        raw = response.read(n + 1)
    if len(raw) != n:
        raise ValueError(f"short shard header: {name}")
    return n + 8, json.loads(raw, object_pairs_hook=unique)


def inventory():
    cfg = json.loads(read_small("config.json"), object_pairs_hook=unique)
    text = cfg["text_config"]
    if (cfg.get("quantization") != {"group_size": 64, "bits": 4, "mode": "affine"}
            or text.get("num_hidden_layers") != 40 or text.get("num_experts") != 256
            or text.get("num_experts_per_tok") != 8 or text.get("hidden_size") != 2048
            or text.get("ple_layer_ids") != [2] or len(text.get("layer_types", [])) != 40):
        raise ValueError("source geometry or encoding differs from pinned model")
    source_index = json.loads(read_small("model.safetensors.index.json"), object_pairs_hook=unique)
    weight_map = source_index["weight_map"]
    tensors = {}
    category = {"expert": 0, "ple_table": 0, "vision": 0, "other": 0}
    for shard in SHARDS:
        header_size, header = shard_header(shard)
        extents = []
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            if name in tensors or weight_map.get(name) != shard:
                raise ValueError(f"duplicate or incorrectly indexed tensor: {name}")
            start, end = tensor["data_offsets"]
            if not 0 <= start < end <= FILES[shard][0] - header_size:
                raise ValueError(f"invalid tensor extent: {name}")
            dtype = tensor["dtype"]
            if dtype not in {"U32", "BF16"}:
                raise ValueError(f"unsupported dtype: {name} {dtype}")
            nelem = 1
            for dim in tensor["shape"]:
                if type(dim) is not int or dim <= 0:
                    raise ValueError(f"invalid tensor shape: {name}")
                nelem *= dim
            if end - start != nelem * (4 if dtype == "U32" else 2):
                raise ValueError(f"invalid tensor size: {name}")
            tensors[name] = (shard, header_size + start, end - start)
            extents.append((start, end))
            key = ("expert" if ".switch_mlp." in name else
                   "ple_table" if ".ple_embedding.ngram_embedding." in name else
                   "vision" if name.startswith("model.vision_tower.") else "other")
            category[key] += end - start
        extents.sort()
        if any(a[1] > b[0] for a, b in zip(extents, extents[1:])):
            raise ValueError(f"overlapping source tensors: {shard}")
    if set(tensors) != set(weight_map) or len(tensors) != 2604:
        raise ValueError("source tensor coverage mismatch")
    if sum(category.values()) != source_index["metadata"]["total_size"]:
        raise ValueError("indexed tensor size mismatch")
    return {"schema": SCHEMA, "repository": REPO, "revision": REVISION,
            "quantization": cfg["quantization"], "tensor_count": len(tensors),
            "tensor_bytes": sum(category.values()), "bytes_by_role": category,
            "vision_runtime_ready": False, "mtp_runtime_ready": False}


def package_directory(entries, evidence):
    return json.dumps({"source": evidence, "files": entries}, sort_keys=True,
                      separators=(",", ":")).encode()


def copy_source(out, name):
    size, _ = FILES[name]
    source_hash, oid = source_digest(name)
    payload_hash = hashlib.sha256()
    count = 0
    retries = 0
    while count < size:
        headers = {"Accept-Encoding": "identity"}
        if count:
            headers["Range"] = f"bytes={count}-{size-1}"
        request = urllib.request.Request(url_for(name), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                if response.headers.get("Content-Encoding") not in (None, "identity"):
                    raise ValueError(f"compressed source stream: {name}")
                if count:
                    expected = f"bytes {count}-{size-1}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"source resume range refusal: {name}")
                elif (response.status != 200 or
                      response.headers.get("Content-Length") not in (None, str(size))):
                    raise ValueError(f"source stream length/status refusal: {name}")
                while count < size:
                    if count % (64 * CHUNK) == 0 and shutil.disk_usage(Path(out.name).parent).free < RESERVE + CHUNK:
                        raise ValueError(f"disk reserve exhausted during source stream: {name}")
                    block = response.read(min(CHUNK, size - count))
                    if not block:
                        raise EOFError(f"short source stream: {name}")
                    out.write(block)
                    count += len(block)
                    source_hash.update(block)
                    payload_hash.update(block)
                if response.read(1):
                    raise ValueError(f"oversized source stream: {name}")
        except (urllib.error.URLError, TimeoutError, ConnectionError,
                http.client.IncompleteRead, EOFError):
            retries += 1
            if retries > 4 or count >= size:
                raise
            print(f"SOURCE_RESUME {name} offset={count} attempt={retries}", flush=True)
    if source_hash.hexdigest() != oid:
        raise ValueError(f"source hash mismatch: {name}")
    return payload_hash.hexdigest()


def file_identity(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("not a regular bin")
    return {"dev": st.st_dev, "ino": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def build(path, evidence):
    # Source materialization only: not inference readiness or memory admission.
    if (evidence.get("schema") != SCHEMA or evidence.get("repository") != REPO or
            evidence.get("revision") != REVISION or
            evidence.get("tensor_count") != 2604):
        raise ValueError("unadmitted source inventory")
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink() or path.with_name(path.name + ".partial").exists():
        raise ValueError("target or its partial already exists; will not replace")
    needed = PREFIX + sum(size for size, _ in FILES.values()) + 2 * CHUNK + RESERVE
    free = shutil.disk_usage(path.parent).free
    if free < needed:
        raise ValueError(f"disk admission failed: free={free} required={needed}")
    partial = path.with_name(path.name + ".partial")
    entries = {}
    with partial.open("xb") as out:
        out.write(bytes(PREFIX))
        for name in FILES:
            offset = out.tell()
            digest = copy_source(out, name)
            entries[name] = {"offset": offset, "size": FILES[name][0],
                             "sha256": digest, "source_oid": FILES[name][1]}
            out.flush()
            os.fsync(out.fileno())
            print(f"SOURCE_VERIFIED {name} {FILES[name][0]}", flush=True)
        offset = out.tell()
        directory = package_directory(entries, {key: evidence[key] for key in
                                                ("schema", "repository", "revision")})
        out.write(directory)
        total = out.tell()
        out.seek(0)
        out.write(HEADER.pack(MAGIC, offset, len(directory), total))
        out.flush()
        os.fsync(out.fileno())
    verify(partial, full=True)
    os.replace(partial, path)
    print(f"ONE_BIN_READY {path} {file_identity(path)['size']}", flush=True)


def verify(path, full=False, result=None, borrowed_fd=None):
    owned = borrowed_fd is None
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW) if owned else borrowed_fd
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size < PREFIX:
            raise ValueError("invalid bin")
        identity = {"dev": st.st_dev, "ino": st.st_ino, "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}
        if file_identity(path) != identity:
            raise ValueError("bin identity changed")
        prefix = os.pread(fd, PREFIX, 0)
        if len(prefix) != PREFIX:
            raise ValueError("short bin header")
        magic, offset, length, total = HEADER.unpack_from(prefix)
        if magic != MAGIC or total != st.st_size or not PREFIX <= offset < total or length != total - offset or length > CHUNK:
            raise ValueError("invalid bin directory extent")
        directory_bytes = os.pread(fd, length, offset)
        if len(directory_bytes) != length:
            raise ValueError("short bin directory")
        directory = json.loads(directory_bytes, object_pairs_hook=unique)
        if (directory["source"]["schema"] != SCHEMA or
            directory["source"]["repository"] != REPO or
            directory["source"]["revision"] != REVISION):
            raise ValueError("wrong bin source")
        cursor = PREFIX
        if set(directory["files"]) != set(FILES):
            raise ValueError("bin entry coverage mismatch")
        bin_hash = hashlib.sha256(prefix) if full else None
        for name in FILES:
            entry = directory["files"][name]
            size, oid = FILES[name]
            if entry["offset"] != cursor or entry["size"] != size or entry["source_oid"] != oid:
                raise ValueError(f"bin extent mismatch: {name}")
            if full:
                digest = hashlib.sha256()
                source_hash, expected_oid = source_digest(name)
                for at in range(cursor, cursor + size, CHUNK):
                    block = os.pread(fd, min(CHUNK, cursor + size - at), at)
                    if len(block) != min(CHUNK, cursor + size - at):
                        raise ValueError(f"short bin read: {name}")
                    digest.update(block)
                    source_hash.update(block)
                    bin_hash.update(block)
                if digest.hexdigest() != entry["sha256"] or source_hash.hexdigest() != expected_oid:
                    raise ValueError(f"bin source identity mismatch: {name}")
            cursor += size
        end = os.fstat(fd)
        if (cursor != offset or file_identity(path) != identity or
            (end.st_dev, end.st_ino, end.st_size, end.st_mtime_ns, end.st_ctime_ns) !=
            (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)):
            raise ValueError("bin identity changed")
        if result is not None:
            result.update(identity=identity,
                          header_directory_sha256=hashlib.sha256(prefix + directory_bytes).hexdigest())
            if full:
                bin_hash.update(directory_bytes)
                result["sha256"] = bin_hash.hexdigest()
        label = "BIN_SOURCE_VERIFIED" if full else "BIN_STRUCTURAL_ONLY"
        print(f"{label} entries={len(FILES)} bytes={st.st_size}")
        return directory
    finally:
        if owned:
            os.close(fd)

def _read_receipt(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid() or
                before.st_mode & 0o077 or not 2 <= before.st_size <= 16384):
            raise ValueError("unsafe Qwen4 authentication receipt")
        raw = os.read(fd, before.st_size + 1)
        after = os.fstat(fd)
        if (len(raw) != before.st_size or
                (before.st_dev, before.st_ino, before.st_size,
                 before.st_mtime_ns, before.st_ctime_ns) !=
                (after.st_dev, after.st_ino, after.st_size,
                 after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("Qwen4 authentication receipt changed while reading")
        return json.loads(raw, object_pairs_hook=unique)
    finally:
        os.close(fd)

def authenticate(path, receipt_path):
    if path.absolute() == receipt_path.absolute():
        raise ValueError("receipt must not replace the bin")
    report = {}
    verify(path, full=True, result=report)
    if file_identity(path) != report["identity"]:
        raise ValueError("bin changed after authentication")
    receipt = {"schema": AUTH_SCHEMA, "bin_path": str(path.absolute()),
               "source_revision": REVISION, "identity": report["identity"],
               "sha256": report["sha256"],
               "header_directory_sha256": report["header_directory_sha256"]}
    return _publish_receipt(path, receipt_path, receipt, report["identity"])


def _publish_receipt(path, receipt_path, receipt, identity):
    parent = receipt_path.parent.resolve(strict=True)
    target = parent / receipt_path.name
    raw = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if file_identity(path) != identity:
            raise ValueError("source changed before receipt publication")
        os.replace(temporary, target)
        dirfd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(dirfd)
        finally:
            os.close(dirfd)
    finally:
        if fd >= 0:
            os.close(fd)
        if os.path.exists(temporary):
            os.unlink(temporary)
    return receipt

def open_authenticated_fd(path, receipt_path):
    """Return the checked read-only bin descriptor; caller owns its close."""
    receipt = _read_receipt(receipt_path)
    if (not isinstance(receipt, dict) or set(receipt) != {
            "schema", "bin_path", "source_revision", "identity", "sha256",
            "header_directory_sha256"} or receipt["schema"] != AUTH_SCHEMA or
            receipt["bin_path"] != str(path.absolute()) or
            receipt["source_revision"] != REVISION or
            not isinstance(receipt["sha256"], str) or
            len(receipt["sha256"]) != 64 or
            any(c not in "0123456789abcdef" for c in receipt["sha256"])):
        raise ValueError("invalid Qwen4 authentication receipt")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        report = {}
        verify(path, full=False, result=report, borrowed_fd=fd)
        if (receipt["identity"] != report["identity"] or
                receipt["header_directory_sha256"] != report["header_directory_sha256"]):
            raise ValueError("Qwen4 authenticated bin identity drift")
        print(f"BIN_AUTHENTICATED bytes={report['identity']['size']} receipt={receipt_path}")
        return fd
    except BaseException:
        os.close(fd)
        raise

def open_authenticated(path, receipt_path):
    fd = open_authenticated_fd(path, receipt_path)
    os.close(fd)


# Fixed layouts in mtp.h and dflash.inc belong to these exact bytes.
ASSISTANTS = {
    "mtp": ("Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed",
            "a7c3f271bac2facd612acce4235035114755eb3b", 579729704, 58, 6824,
            "fc48007df466c292305bd3c66a5c2984c34af12466bf88b56fd91213b211cdc9",
            "3b0ea036e2e41e796ae6cd5317817baec8b82f2b155498824c6e71bd7291386e"),
    "dflash": ("RadixArk/Qwen4-35B-A3B-Dflash2",
               "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8", 790326352, 81, 8784,
               "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
               "a3562ece2f7fc3890edb01a8826e90844e3100afae773055755ee308d0385675"),
}


def open_assistant_fd(directory, mode, *, authenticate=False):
    repo, rev, size, tensors, header, digest, header_digest = ASSISTANTS[mode]
    path = directory.resolve(strict=True) / f"{mode}-{digest[:12]}.safetensors"
    target = path.with_name(path.name + ".receipt.json")
    identity = file_identity(path)
    expected = dict(identity, file=str(path), repo=repo, revision=rev,
                    sha256=digest, tensors=tensors)
    if identity["size"] != size or (not authenticate and _read_receipt(target) != expected):
        raise ValueError(f"{mode} assistant identity mismatch")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        def check_identity():
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or any(
                    getattr(st, "st_" + k) != v for k, v in identity.items()):
                raise ValueError(f"{mode} assistant changed during authentication")

        check_identity()
        if hashlib.sha256(os.pread(fd, header, 0)).hexdigest() != header_digest:
            raise ValueError(f"invalid {mode} assistant header")
        if authenticate:
            sha = hashlib.sha256()
            while chunk := os.read(fd, 4 * 1024 * 1024):
                sha.update(chunk)
            if sha.hexdigest() != digest:
                raise ValueError(f"invalid {mode} assistant checksum")
            check_identity()
            _publish_receipt(path, target, expected, identity)
        check_identity()
        return fd
    except BaseException:
        os.close(fd)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "build", "verify", "authenticate", "open",
                                           "authenticate-assistant"))
    parser.add_argument("--assistant", choices=ASSISTANTS)
    parser.add_argument("--assistant-dir", type=Path)
    parser.add_argument("--output", type=Path, help="single destination model.bin (external package directory)")
    parser.add_argument("--receipt", type=Path, help="host-local owner-only authentication receipt")
    parser.add_argument("--full", action="store_true", help="recheck every embedded byte (verify only)")
    args = parser.parse_args()
    if args.action == "authenticate-assistant":
        if not args.assistant or not args.assistant_dir:
            parser.error("authenticate-assistant requires --assistant and --assistant-dir")
        os.close(open_assistant_fd(args.assistant_dir, args.assistant, authenticate=True))
    elif args.action == "plan":
        print(json.dumps(inventory(), sort_keys=True, indent=2))
    elif args.action == "build":
        if not args.output:
            parser.error("build requires --output")
        build(args.output, inventory())
    elif args.action == "verify":
        if not args.output:
            parser.error("verify requires --output")
        verify(args.output, full=args.full)
    else:
        if not args.output or not args.receipt:
            parser.error(f"{args.action} requires --output and --receipt")
        if args.action == "authenticate":
            authenticate(args.output, args.receipt)
        else:
            open_authenticated(args.output, args.receipt)


if __name__ == "__main__":
    main()
