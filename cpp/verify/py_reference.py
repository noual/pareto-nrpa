"""Run the original Python ParetoNRPA (search_algorithms/pareto_nrpa/pareto_nrpa.py)
on a MO-TSPTW, MOTSP or MOCVRP instance and write the same outputs as the C++ binary, so the two can
be compared byte for byte.

The algorithm code is used unmodified. The harness only:
  * stubs search_spaces.radar.radar_node (imports torch/torchinfo, unrelated to TSPTW),
  * seeds `random` and `np.random` right before building the algorithm,
  * wraps ParetoNRPA.next to log every playout (read-only),
  * optionally replaces the plotting callback with a no-op (--no-callback).

Usage (from anywhere, with the `moo` conda env):
  python cpp/verify/py_reference.py --instance rc_201.1 --level 3 --n-iter 8000 --seed 0 \
      --dump py.dump --trace py.trace --policies py.pol
"""
import argparse
import contextlib
import os
import random
import struct
import sys
import time
import types

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, REPO)
os.chdir(os.path.join(REPO, "run"))  # the Python code uses paths relative to run/

_radar = types.ModuleType("search_spaces.radar.radar_node")
_radar.RadarCell = None
sys.modules["search_spaces.radar.radar_node"] = _radar

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from yacs.config import CfgNode  # noqa: E402
from search_algorithms.pareto_nrpa.pareto_nrpa import ParetoNRPA  # noqa: E402


def bits(x):
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-space", default="tsptw_moo", choices=["tsptw_moo", "motsp", "mocvrp"])
    ap.add_argument("--instance", required=True)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=100000)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--n-policies", type=int, default=4)
    ap.add_argument("--softmax-temp", type=int, default=1)
    ap.add_argument("--max-time", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-callback", action="store_true", help="replace the matplotlib callback by a no-op")
    ap.add_argument("--dump")
    ap.add_argument("--trace")
    ap.add_argument("--policies")
    ap.add_argument("--dump-instance")
    args = ap.parse_args()

    config = CfgNode({
        "df_path": "none",
        "search": {
            "level": args.level,
            "nrpa_alpha": args.alpha,
            "nrpa_lr_update": False,
            "softmax_temp": args.softmax_temp,
            "playouts_per_selection": 1,
            "n_iter": args.n_iter,
            "n_policies": args.n_policies,
            "max_time": args.max_time,
        },
        "disable_tqdm": "true",
        "callback": "true",
        "seed": args.seed,
    })

    trace_lines = []
    if args.trace:
        original_next = ParetoNRPA.next

        def traced_next(self, index, policy_manager):
            ind, seq = original_next(self, index, policy_manager)
            F = ind.F
            trace_lines.append("E %d %d %s %s %s" % (self.advancement, int(index), bits(F[0]), bits(F[1]),
                                                     " ".join(str(int(a[0])) for a in seq)))
            return ind, seq

        ParetoNRPA.next = traced_next

    random.seed(args.seed)
    np.random.seed(args.seed)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        alg = ParetoNRPA(config)
        alg.adapt_search_space(args.search_space, args.instance)
        if args.no_callback:
            alg.callback = lambda *a, **k: None
        t0 = time.perf_counter()
        res = alg.main_loop()
        secs = time.perf_counter() - t0

    hv = alg.hypervolume_history
    print("instance=%s level=%d n_iter/level=%d seed=%d playouts=%d time=%.3fs front_size=%d final_hv=%.10g"
          % (args.instance, args.level, alg.n_iter, args.seed, alg.advancement, secs, len(res.F),
             hv[-1] if hv else 0.0))

    if args.trace:
        with open(args.trace, "w") as f:
            f.write("".join(l + "\n" for l in trace_lines))
    if args.dump:
        with open(args.dump, "w") as f:
            f.write("n_iter %d\nadvancement %d\n" % (alg.n_iter, alg.advancement))
            for k, h in enumerate(hv):
                f.write("H %d %s\n" % (k, bits(h)))
            for x, F, p in zip(res.X, res.F, res.P):
                f.write("R %d %s %s %s\n" % (int(p), bits(F[0]), bits(F[1]), " ".join(str(int(np.ravel(a)[0])) for a in x)))
            for p in sorted(alg.pm.weights):
                f.write("W %d %s\n" % (p, bits(alg.pm.weights[p])))
    n = alg.root.state.travel_matrix.shape[0]
    if args.policies:
        with open(args.policies, "w") as f:
            for p in sorted(alg.pm.policies):
                pol = alg.pm.policies[p]
                for code in range(n * n):
                    f.write("%d %d %.17g\n" % (p, code, float(pol.get(code, 0))))
    if args.dump_instance:
        st = alg.root.state
        with open(args.dump_instance, "w") as f:
            f.write("n %d\nnadir %s %s\n" % (n, bits(alg.nadir[0]), bits(alg.nadir[1])))
            if args.search_space == "tsptw_moo":
                for i in range(n):
                    e, l = st.cities_data[i]["time_window"]
                    f.write("tw %d %d %d\n" % (i, e, l))
                mats = [st.travel_matrix, st.cost_matrix]
            elif args.search_space == "motsp":
                mats = [st.instance.d1, st.instance.d2]
            else:
                f.write("capacity %d\n" % st.instance.capacity)
                for i in range(n):
                    f.write("demand %d %d\n" % (i, st.instance.demand[i]))
                mats = [st.instance.dist]
            for i in range(n):
                for j in range(n):
                    f.write("m %d %d %s %s\n" % (i, j, " ".join(bits(M[i, j]) for M in mats), bits(alg.b[(i, j)])))

if __name__ == "__main__":
    main()
