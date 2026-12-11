"""Run the original Python Pareto-MCTS (search_algorithms/pareto_mcts.py::Pareto_UCT) and write
the same outputs as build/pareto_mcts, for byte-for-byte comparison.

The algorithm code is used as is. The harness only:
  * stubs search_spaces.radar.radar_node (imports torch, unrelated),
  * seeds `random` and `np.random` right before building the algorithm,
  * wraps Pareto_UCT._playout to log every playout (read-only),
  * --no-callback: replaces the matplotlib callback by a no-op.

  python cpp/verify/py_mcts.py --search-space tsptw_moo --instance rc_201.1 --n-iter 1000 --seed 0 \
      --dump py.dump --trace py.trace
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
from search_algorithms.pareto_mcts import Pareto_UCT  # noqa: E402


def bits(x):
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search-space", default="tsptw_moo", choices=["tsptw_moo", "motsp", "mocvrp"])
    ap.add_argument("--instance", required=True)
    ap.add_argument("--n-iter", type=int, default=10000)
    ap.add_argument("--C", type=float, default=1)
    ap.add_argument("--playouts-per-selection", type=int, default=10)
    ap.add_argument("--max-time", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-callback", action="store_true", help="replace the matplotlib callback by a no-op")
    ap.add_argument("--dump")
    ap.add_argument("--trace")
    args = ap.parse_args()

    config = CfgNode({
        "df_path": "none",
        "search": {
            "n_iter": args.n_iter,
            "C": int(args.C) if float(args.C).is_integer() else args.C,
            "playouts_per_selection": args.playouts_per_selection,
            "max_time": args.max_time,
        },
        "disable_tqdm": "true",
        "seed": args.seed,
        "callback": "true",
    })

    trace_lines = []
    if args.trace:
        original_playout = Pareto_UCT._playout

        def traced_playout(self, node):
            reward = original_playout(self, node)
            ind = self.optimal_set[-1]
            trace_lines.append("E %d %s %s %s" % (self.advancement, bits(ind.F[0]), bits(ind.F[1]),
                                                  " ".join(str(int(c)) for c in ind.X)))
            return reward

        Pareto_UCT._playout = traced_playout

    random.seed(args.seed)
    np.random.seed(args.seed)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        alg = Pareto_UCT(config)
        alg.adapt_search_space(args.search_space, args.instance)
        if args.no_callback:
            alg.callback = lambda *a, **k: None
        t0 = time.perf_counter()
        res = alg.main_loop()
        secs = time.perf_counter() - t0

    hv = alg.hypervolume_history
    print("search_space=%s instance=%s seed=%d playouts=%d time=%.3fs front_size=%d final_hv=%.10g"
          % (args.search_space, args.instance, args.seed, alg.advancement, secs, len(res.F), hv[-1] if hv else 0.0))
    if args.trace:
        with open(args.trace, "w") as f:
            f.write("".join(l + "\n" for l in trace_lines))
    if args.dump:
        with open(args.dump, "w") as f:
            f.write("advancement %d\n" % alg.advancement)
            for k, h in enumerate(hv):
                f.write("H %d %s\n" % (k, bits(h)))
            for x, F in zip(res.X, res.F):
                f.write("R %s %s %s\n" % (bits(F[0]), bits(F[1]), " ".join(str(int(c)) for c in np.ravel(x))))


if __name__ == "__main__":
    main()
