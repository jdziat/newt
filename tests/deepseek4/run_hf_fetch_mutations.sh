#!/bin/sh
# Mutation check of tests/deepseek4/hf_fetch.py (Task 9a): each source edit below must make tests/deepseek4/test_hf_fetch.py FAIL. The file is restored on exit,
# on INT and on TERM. Usage: run_hf_fetch_mutations.sh PYTHON     (e.g. /tmp/dsv4venv/bin/python)
set -u
PY=$1
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/hf_fetch.py"
if [ -e "$SRC.orig" ]; then
    echo "refusing to start: $SRC.orig exists (a previous run was killed before it could restore the source)." >&2
    echo "recover with:  cp '$SRC.orig' '$SRC' && rm '$SRC.orig'   (check 'git diff $SRC' first), then run again" >&2
    exit 2
fi
cp "$SRC" "$SRC.orig"
restore() { cp "$SRC.orig" "$SRC" 2>/dev/null; rm -f "$SRC.orig"; }
trap restore EXIT
trap 'restore; exit 130' INT
trap 'restore; exit 143' TERM
status=0
run() {
    name=$1; old=$2; new=$3
    cp "$SRC.orig" "$SRC"
    "$PY" - "$SRC" "$old" "$new" <<'PYEOF' || { echo "$name: mutation did not apply"; status=1; return; }
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
assert s.count(old) == 1, old
open(p, "w").write(s.replace(old, new))
PYEOF
    if "$PY" -I -m pytest -q -p no:cacheprovider -x "$HERE/test_hf_fetch.py" >/dev/null 2>&1; then echo "$name: NOT CAUGHT"; status=1; else echo "$name: caught"; fi
}
run "no sha256 check"            '        if got != want:' '        if False:'
run "no --max-bytes guard"       'if args.max_bytes is not None and' 'if False and args.max_bytes is not None and'
run "no dest ownership check"    '        if entries and not marker.exists():' '        if False:'
run "dry run does not stop"      '        if args.dry_run:' '        if False:'
run "no shard-name check"        'if not SHARD_RE.match(s) or' 'if False and not SHARD_RE.match(s) or'
run "no Range resume"            '{"Range": f"bytes={have}-"} if have else None' 'None'
run "unverified shards accepted" '        if unverified and not args.allow_unverified:' '        if False:'
run "no --min-free guard"        '    if need + reserved + min_free > free:' '    if False:'
run "no free-space reservation"  '            need_free(dest, need, min_free, what, self.reserved)' '            need_free(dest, need, min_free, what, 0)'
run "falls back to main"         '            raise Refused(f"cannot resolve the commit sha of main' '            return "main"
            raise Refused(f"cannot resolve the commit sha of main'
run "revision not checked"       '            if m.get("revision") != revision:' '            if False:'
exit $status
