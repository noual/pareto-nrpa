"""Re-run only the C++ side of every comparison in a directory filled by run_one.sh,
run_baseline.sh or run_mcts.sh, and compare it with the Python outputs already there.
Useful after changing the C++ code (the Python runs are the slow part).

  python verify/recheck_dir.py OUTDIR [-j 8]
"""
import argparse
import glob
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CPP = os.path.dirname(HERE)
DATA = {"tsptw_moo": "tsptw", "motsp": "motsp", "mocvrp": "mocvrp"}
SS = "(tsptw_moo|motsp|mocvrp)"
PATTERNS = [
    ("mcts", re.compile(rf"^mcts_{SS}_(.+)_N(\d+)_P(\d+)_C([^_]+)_S(\d+)$")),
    ("base", re.compile(rf"^{SS}_(nsga2|moead|smsemoa|pls|mpls)_(.+)_N(\d+)_S(\d+)$")),
    ("nrpa", re.compile(rf"^{SS}_(.+)_L(\d+)_N(\d+)_S(\d+)$")),
]


def command(tag, out):
    for kind, pat in PATTERNS:
        m = pat.match(tag)
        if not m:
            continue
        g = m.groups()
        ss = g[0]
        common = ["--search-space", ss, "--data-dir", os.path.join(CPP, "..", "data", DATA[ss]),
                  "--dump", out + ".dump", "--trace", out + ".trace"]
        if kind == "mcts":
            _, inst, n, pps, c, seed = g
            return [os.path.join(CPP, "build", "pareto_mcts"), "--instance", inst, "--n-iter", n,
                    "--playouts-per-selection", pps, "--C", c, "--seed", seed] + common
        if kind == "base":
            _, algo, inst, n, seed = g
            return [os.path.join(CPP, "build", "moo_baselines"), "--algo", algo, "--instance", inst,
                    "--n-iter", n, "--seed", seed] + common
        _, inst, level, n, seed = g
        return [os.path.join(CPP, "build", "pareto_nrpa"), "--instance", inst, "--level", level, "--n-iter", n,
                "--seed", seed, "--policies", out + ".pol", "--dump-instance", out + ".inst"] + common
    return None


def one(py_dump):
    tag = os.path.basename(py_dump)[:-len(".py.dump")]
    d = os.path.dirname(py_dump)
    cc = os.path.join(d, tag + ".cc")
    cmd = command(tag, cc)
    if cmd is None:
        return "SKIP " + tag
    subprocess.run(cmd + ["--quiet"], check=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "compare.py"), os.path.join(d, tag + ".py"), cc],
                       capture_output=True, text=True)
    return r.stdout.strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("-j", type=int, default=8)
    args = ap.parse_args()
    dumps = sorted(glob.glob(os.path.join(args.outdir, "*.py.dump")))
    with ThreadPoolExecutor(args.j) as ex:
        results = list(ex.map(one, dumps))
    for line in results:
        print(line)
    ok = sum(l.startswith("OK") for l in results)
    print("%d/%d OK" % (ok, len(results)))
    sys.exit(0 if ok == len(results) else 1)
