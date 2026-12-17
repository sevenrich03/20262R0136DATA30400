#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2
python prepare.py "${1:-project_release.zip}"
python lexical.py
OPENBLAS_NUM_THREADS=4 python dense.py
python phrases.py
python rerank.py
python audit.py
