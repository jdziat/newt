#!/bin/sh
# usage: test-littlebit-moe-fixture.sh <test-littlebit-moe binary> <scripts/littlebit dir>
# Builds the granitemoe converter fixture with python3 and runs the C++ MoE test on it. Exits 77 (SKIP) only when python3,
# numpy or gguf-py are missing.
set -e
BIN=$1
SCRIPTS=$2
python3 -c "import numpy, gguf" 2>/dev/null || { echo "SKIP: python3 with numpy and gguf is needed"; exit 77; }
DIR=$(mktemp -d)
trap 'rm -rf "$DIR"' EXIT
python3 "$SCRIPTS/make_moe_fixture.py" --out "$DIR"
"$BIN" "$DIR"
