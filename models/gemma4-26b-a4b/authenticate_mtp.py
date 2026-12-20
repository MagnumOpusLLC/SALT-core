#!/usr/bin/env python3
"""Authenticate Google's exact BF16 assistant once on the serving host."""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import tempfile

REPO = 'google/gemma-4-26B-A4B-it-assistant'
REVISION = '6e5aaaf4c42b98394530b8fda2e95cadd65c151c'
DIGEST = '006c8713b29b046e296c0f0b7c524aa9264ae07ae8b0c3888b9bc062242297ff'
SIZE = 839427840


def identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def authenticate(path):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
        before = os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != SIZE:
            raise ValueError('wrong Gemma 4 assistant type or size')
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != DIGEST or identity(os.fstat(f.fileno())) != identity(before):
            raise ValueError('Gemma 4 assistant mismatch or changed during authentication')
    receipt = path.with_name(path.name + '.salt-mtp')
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as out:
        print('G4MTP1', DIGEST, *identity(before), file=out)
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, receipt)
    print(REPO, REVISION, DIGEST, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    authenticate(parser.parse_args().source)
