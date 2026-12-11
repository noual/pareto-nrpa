#!/usr/bin/env bash
# Run one Python baseline and its C++ port with identical settings and compare.
# Environment: SS (search space, default tsptw_moo), PYTHON (default: python)
#   verify/run_baseline.sh OUTDIR ALGO INSTANCE N_ITER SEED [extra py_baselines.py flags, e.g. --stable-ties --no-plot]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CPP_DIR="$(dirname "$HERE")"
PYTHON="${PYTHON:-python}"
SS="${SS:-tsptw_moo}"   # search space: tsptw_moo | motsp | mocvrp
case "$SS" in tsptw_moo) DATA="tsptw" ;; *) DATA="$SS" ;; esac
OUT="$1"; ALGO="$2"; INST="$3"; NITER="$4"; SEED="$5"; shift 5
mkdir -p "$OUT"
TAG="${SS}_${ALGO}_${INST}_N${NITER}_S${SEED}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON" "$HERE/py_baselines.py" --search-space "$SS" --algo "$ALGO" --instance "$INST" --n-iter "$NITER" --seed "$SEED" \
    --dump "$OUT/$TAG.py.dump" --trace "$OUT/$TAG.py.trace" "$@" > "$OUT/$TAG.py.log" 2> "$OUT/$TAG.py.err"
"$CPP_DIR/build/moo_baselines" --search-space "$SS" --data-dir "$CPP_DIR/../data/$DATA" --algo "$ALGO" --instance "$INST" \
    --n-iter "$NITER" --seed "$SEED" --dump "$OUT/$TAG.cc.dump" --trace "$OUT/$TAG.cc.trace" > "$OUT/$TAG.cc.log"
"$PYTHON" "$HERE/compare.py" "$OUT/$TAG.py" "$OUT/$TAG.cc"
