#!/usr/bin/env bash
# Run Python and C++ Pareto-NRPA with identical settings and compare their outputs.
#   verify/run_one.sh OUTDIR INSTANCE LEVEL N_ITER SEED [extra py_reference.py flags]
# Environment: SS (search space, default tsptw_moo), PYTHON (default: python), CPP_BIN (default: build/pareto_nrpa relative to cpp/)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CPP_DIR="$(dirname "$HERE")"
PYTHON="${PYTHON:-python}"
SS="${SS:-tsptw_moo}"   # search space: tsptw_moo | motsp | mocvrp
case "$SS" in tsptw_moo) DATA="tsptw" ;; *) DATA="$SS" ;; esac
CPP_BIN="${CPP_BIN:-$CPP_DIR/build/pareto_nrpa}"
OUT="$1"; INST="$2"; LEVEL="$3"; NITER="$4"; SEED="$5"; shift 5
mkdir -p "$OUT"
TAG="${SS}_${INST}_L${LEVEL}_N${NITER}_S${SEED}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$PYTHON" "$HERE/py_reference.py" --search-space "$SS" --instance "$INST" --level "$LEVEL" --n-iter "$NITER" --seed "$SEED" \
    --dump "$OUT/$TAG.py.dump" --trace "$OUT/$TAG.py.trace" --policies "$OUT/$TAG.py.pol" \
    --dump-instance "$OUT/$TAG.py.inst" "$@" > "$OUT/$TAG.py.log" 2> "$OUT/$TAG.py.err"
"$CPP_BIN" --search-space "$SS" --data-dir "$CPP_DIR/../data/$DATA" --instance "$INST" --level "$LEVEL" --n-iter "$NITER" --seed "$SEED" \
    --dump "$OUT/$TAG.cc.dump" --trace "$OUT/$TAG.cc.trace" --policies "$OUT/$TAG.cc.pol" \
    --dump-instance "$OUT/$TAG.cc.inst" > "$OUT/$TAG.cc.log"
"$PYTHON" "$HERE/compare.py" "$OUT/$TAG.py" "$OUT/$TAG.cc"
