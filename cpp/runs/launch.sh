#!/usr/bin/env bash
# Launch the C++ runs (run_all.py) in a detached screen session on this machine.
#
#   cpp/runs/launch.sh [run_all.py options...]
#   e.g. cpp/runs/launch.sh -j 200 --nice 5
#
# Follow it:   screen -r cpp_runs        (detach again with Ctrl-a d)
#              tail -f run/results/cpp_runs/progress.log
# Stop it:     screen -S cpp_runs -X stuff $'\003'   (Ctrl-C: finished runs are kept)
# Resume it:   launch it again with the same options; finished runs are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SESSION="${SESSION:-cpp_runs}"
OUT="$REPO/run/results/cpp_runs"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do [[ "${args[i]}" == "--out" ]] && OUT="${args[i + 1]}"; done

if screen -ls | grep -q "[.]$SESSION[[:space:]]"; then
    echo "a screen session named $SESSION is already running on $(hostname): screen -r $SESSION" >&2
    exit 1
fi
mkdir -p "$OUT"
cmd="cd $(printf %q "$REPO") && python3 cpp/runs/run_all.py --out $(printf %q "$OUT")"
for a in "${args[@]}"; do cmd+=" $(printf %q "$a")"; done
cmd+=" 2>&1 | tee -a $(printf %q "$OUT/screen.log"); echo; echo 'run_all.py exited; press Enter to close'; read"
screen -dmS "$SESSION" bash -c "$cmd"
echo "started screen session '$SESSION' on $(hostname); outputs in $OUT"
echo "  screen -r $SESSION    |    tail -f $OUT/progress.log"
