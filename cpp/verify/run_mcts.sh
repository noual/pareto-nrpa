#!/usr/bin/env bash
# Run Python and C++ Pareto-MCTS with identical settings and compare their outputs.
#   verify/run_mcts.sh OUTDIR INSTANCE N_ITER SEED [extra py_mcts.py flags, e.g. --no-callback]
# Environment: SS (search space, default tsptw_moo), PYTHON (default: python),
#              PPS (playouts per selection, default 10), C (default 1)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CPP_DIR="$(dirname "$HERE")"
PYTHON="${PYTHON:-python}"
SS="${SS:-tsptw_moo}"
PPS="${PPS:-10}"
C="${C:-1}"
case "$SS" in tsptw_moo) DATA="tsptw" ;; *) DATA="$SS" ;; esac
OUT="$1"; INST="$2"; NITER="$3"; SEED="$4"; shift 4
mkdir -p "$OUT"
TAG="mcts_${SS}_${INST}_N${NITER}_P${PPS}_C${C}_S${SEED}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON" "$HERE/py_mcts.py" --search-space "$SS" --instance "$INST" --n-iter "$NITER" --seed "$SEED" \
    --playouts-per-selection "$PPS" --C "$C" \
    --dump "$OUT/$TAG.py.dump" --trace "$OUT/$TAG.py.trace" "$@" > "$OUT/$TAG.py.log" 2> "$OUT/$TAG.py.err"
"$CPP_DIR/build/pareto_mcts" --search-space "$SS" --data-dir "$CPP_DIR/../data/$DATA" --instance "$INST" \
    --n-iter "$NITER" --seed "$SEED" --playouts-per-selection "$PPS" --C "$C" \
    --dump "$OUT/$TAG.cc.dump" --trace "$OUT/$TAG.cc.trace" > "$OUT/$TAG.cc.log"
"$PYTHON" "$HERE/compare.py" "$OUT/$TAG.py" "$OUT/$TAG.cc"
