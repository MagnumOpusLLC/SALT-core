"""Legacy path: use tools/long-context/run.sh for bounded offline PREFILL."""
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    entry = Path(__file__).resolve().parents[2] / 'tools/long-context/run.sh'
    os.environ['SALT_BUILD_PYTHON'] = sys.executable
    os.execvp('bash', ['bash', str(entry), *sys.argv[1:]])
