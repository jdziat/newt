#!/bin/sh
# usage: test-littlebit-model-fixture.sh <test-littlebit-model binary> <scripts/littlebit dir>
# Builds the converter fixture with python3 and runs the C++ model test on it. Exits 77 (SKIP) only when python3,
# numpy or gguf-py are missing.
set -e
BIN=$1
SCRIPTS=$2
python3 -c "import numpy, gguf" 2>/dev/null || { echo "SKIP: python3 with numpy and gguf is needed"; exit 77; }
DIR=$(mktemp -d)
trap 'rm -rf "$DIR"' EXIT
python3 "$SCRIPTS/make_model_fixture.py" --out "$DIR" --act-bits
"$BIN" "$DIR"
