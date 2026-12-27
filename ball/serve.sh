#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$(realpath "$0")")"
if [[ -f .env ]]; then source .env; fi
name=N
if [[ $# -gt 0 && $1 != -* ]]; then name=$1; shift; fi
case "$name" in N|D-Fixed|L-7D|R20All-Ref) ;; *) echo "unknown Ball profile" >&2; exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p work
exec 9>work/service.lock
flock -n 9 || { echo "Ball service already running" >&2; exit 1; }
python3 -B deploy/weight_lru.py list
revision=$(python3 -B -c 'import json,sys;print(json.load(open("profiles.json"))["models"][sys.argv[1]]["source_sha256"])' "$name")
export BALL_SOURCE="$PWD/work/service-$name-$revision"
if [[ ! -d $BALL_SOURCE ]]; then
    temp=$(mktemp -d work/build.XXXXXXXX)
    python3 -B training/materialize.py "$name" "$temp/src"
    mv "$temp/src" "$BALL_SOURCE"
    rmdir "$temp"
fi
(cd "$BALL_SOURCE" && sha256sum -c --quiet source.sha256)
python3 -B -c 'import hashlib,json,sys,pathlib
expected=json.load(open("profiles.json"))["models"][sys.argv[1]]["source_sha256"]
if hashlib.sha256(pathlib.Path(sys.argv[2],"source.sha256").read_bytes()).hexdigest()!=expected: raise SystemExit("source mismatch")' "$name" "$BALL_SOURCE"
export PYTHONPATH="$PWD/deploy:$BALL_SOURCE"
exec python3 -B deploy/run_cached.py "$name" "${BALL_PYTHON:-python3}" -B -u "$PWD/deploy/serve.py" "$name" "$@"
