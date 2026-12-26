#!/usr/bin/env bash
# The only normal compute entry is one saved position. Never create a
# checkpoint because a requested replay is missing.
set -euo pipefail
umask 077
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
python=${SALT_BUILD_PYTHON:-python3}
cmd=("$python" -IBu "$here/prefill_stages.py")
if [[ $# == 0 ]]; then exec "${cmd[@]}" --help; fi
case ${1:-} in
  --list|-h|--help) exec "${cmd[@]}" "$@" ;;
esac
[[ $(uname -s) == Linux && -r /proc/meminfo ]] || { echo 'CUDA stage tests require the Linux checkpoint host' >&2; exit 2; }
[[ $(awk '/^MemAvailable:/{printf "%.0f", $2*1024}' /proc/meminfo) -gt 42000000000 ]] || { echo 'insufficient available memory' >&2; exit 2; }
exec systemd-run --user --scope --quiet -p MemoryMax=34000000000 "${cmd[@]}" "$@"
