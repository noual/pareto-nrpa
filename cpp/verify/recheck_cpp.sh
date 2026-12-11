#!/usr/bin/env bash
# Re-run only the C++ side against Python outputs already produced by run_one.sh
# (useful after changing the C++ code: the Python runs are the slow part).
#   verify/recheck_cpp.sh OUTDIR [OUTDIR...]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CPP_DIR="$(dirname "$HERE")"
PYTHON="${PYTHON:-python}"
CPP_BIN="${CPP_BIN:-$CPP_DIR/build/pareto_nrpa}"
status=0
for OUT in "$@"; do
  for dump in "$OUT"/*.py.dump; do
    TAG="$(basename "$dump" .py.dump)"            # INST_L<level>_N<n_iter>_S<seed>
    if [[ ! "$TAG" =~ ^(.+)_L([0-9]+)_N([0-9]+)_S([0-9]+)$ ]]; then continue; fi
    INST="${BASH_REMATCH[1]}"; L="${BASH_REMATCH[2]}"; N="${BASH_REMATCH[3]}"; SEED="${BASH_REMATCH[4]}"
    "$CPP_BIN" --data-dir "$CPP_DIR/../data/tsptw" --instance "$INST" --level "$L" --n-iter "$N" --seed "$SEED" \
        --dump "$OUT/$TAG.cc.dump" --trace "$OUT/$TAG.cc.trace" --policies "$OUT/$TAG.cc.pol" \
        --dump-instance "$OUT/$TAG.cc.inst" > "$OUT/$TAG.cc.log" || status=1
    "$PYTHON" "$HERE/compare.py" "$OUT/$TAG.py" "$OUT/$TAG.cc" || status=1
  done
done
exit $status
