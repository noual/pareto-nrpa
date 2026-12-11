"""Run the original Python NSGA-II / MOEA/D / SMS-EMOA / PLS / MPLS
(search_algorithms/{nsga2,moead,sms_emoa,pareto_local_search}.py) on a MO-TSPTW, MOTSP or MOCVRP
instance and write the same outputs as build/moo_baselines, for byte-for-byte comparison.

The algorithm code is used unmodified. The harness only:
  * stubs modules unrelated to TSPTW that need missing packages (radar/torch, NAS-Bench, opt_einsum),
  * seeds `random` and `np.random` right before building the algorithm,
  * wraps the per-generation callback (GAs) / get_neighbors (PLS) to log a trace (read-only),
  * --no-plot: replaces the per-generation matplotlib Scatter by a no-op (timing only),
  * --stable-ties: replaces numpy's unstable SIMD argsort by a stable one in the two places
    where ties decide the outcome (NSGA-II randomized_argsort, MOEA/D neighbour table).
    This is the tie-breaking rule used by the C++ port; see README.
"""
import argparse
import contextlib
import importlib
import os
import random
import struct
import sys
import time
import types
import zlib

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, REPO)
os.chdir(os.path.join(REPO, "run"))


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


for _m in ["search_spaces.radar.radar_node", "search_spaces.nasbench101.nasbench101_node",
           "search_spaces.nasbench301.nasbench301_node", "opt_einsum", "opt_einsum.paths"]:
    try:
        importlib.import_module(_m)
    except Exception:
        sys.modules[_m] = _Stub(_m)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from yacs.config import CfgNode  # noqa: E402


def bits(x):
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def pop_crc(X, F):
    crc = zlib.crc32(np.ascontiguousarray(np.asarray(X).astype("<i8")).tobytes())
    return zlib.crc32(np.ascontiguousarray(np.asarray(F, dtype=float).astype("<f8")).tobytes(), crc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["nsga2", "moead", "smsemoa", "pls", "mpls"])
    ap.add_argument("--search-space", default="tsptw_moo", choices=["tsptw_moo", "motsp", "mocvrp"])
    ap.add_argument("--instance", required=True)
    ap.add_argument("--n-iter", type=int, default=100000)
    ap.add_argument("--pop-size", type=int, default=250)
    ap.add_argument("--n-offsprings", type=int, default=25)
    ap.add_argument("--n-restarts", type=int, default=25)
    ap.add_argument("--max-time", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stable-ties", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--hv-empty-zero", action="store_true",
                    help="NSGA-II: record HV=0 instead of crashing when no individual has F[0] <= 1e7")
    ap.add_argument("--dump")
    ap.add_argument("--trace")
    args = ap.parse_args()

    config = CfgNode({
        "df_path": "none",
        "search": {"n_iter": args.n_iter, "population_size": args.pop_size, "sample_size": args.n_offsprings,
                   "playouts_per_selection": 1, "max_time": args.max_time, "n_restarts": args.n_restarts},
        "disable_tqdm": "true",
        "seed": args.seed,
    })
    trace = []

    if args.algo in ("pls", "mpls"):
        from search_algorithms import pareto_local_search as mod
        cls = mod.ParetoLocalSearch if args.algo == "pls" else mod.MultiRestartParetoLocalSearch
        original = mod.ParetoLocalSearch.get_neighbors

        def traced(self, s):
            x = np.asarray(s.X)
            trace.append("S %d %08x %s %s" % (self.fn_evaluations, zlib.crc32(x.astype("<i8").tobytes()),
                                              bits(s.F[0]), bits(s.F[1])))
            return original(self, s)

        if args.trace:
            mod.ParetoLocalSearch.get_neighbors = traced
    else:
        modname, clsname = {"nsga2": ("nsga2", "NSGAII"), "moead": ("moead", "MOEADAlgorithm"),
                            "smsemoa": ("sms_emoa", "SMSEMOAAlgorithm")}[args.algo]
        mod = importlib.import_module("search_algorithms." + modname)
        cls = getattr(mod, clsname)
        original_notify = mod.MyCallback.notify

        def traced_notify(self, algorithm):
            if args.hv_empty_zero and args.algo == "nsga2" and not any(e.F[0] <= 1e7 for e in algorithm.pop):
                # nsga2.py's callback raises ValueError when no individual has F[0] <= 1e7;
                # record HV = 0 instead (what the C++ port does) so the run can continue.
                self.data["hypervolume"].append(0.0)
            else:
                original_notify(self, algorithm)
            if args.trace:
                trace.append("G %d %d %08x %s" % (algorithm.n_gen, algorithm.evaluator.n_eval,
                                                  pop_crc(algorithm.pop.get("X"), algorithm.pop.get("F")),
                                                  bits(self.data["hypervolume"][-1])))

        mod.MyCallback.notify = traced_notify
        if args.no_plot:
            class _NoScatter:
                def __init__(self, *a, **k): pass
                def __getattr__(self, name): return lambda *a, **k: self
            mod.Scatter = _NoScatter
        if args.stable_ties:
            import pymoo.operators.survival.rank_and_crowding.classes as rc
            from pymoo.algorithms.moo.moead import MOEAD
            from scipy.spatial.distance import cdist

            def stable_randomized_argsort(A, method="numpy", order="ascending"):
                P = np.random.permutation(len(A))
                I = P[np.argsort(A[P], kind="stable")]
                return I if order == "ascending" else np.flip(I, axis=0)

            rc.randomized_argsort = stable_randomized_argsort
            original_setup = MOEAD._setup

            def stable_setup(self, problem, **kwargs):
                original_setup(self, problem, **kwargs)
                self.neighbors = np.argsort(cdist(self.ref_dirs, self.ref_dirs), axis=1, kind="stable")[:, :self.n_neighbors]

            MOEAD._setup = stable_setup

    random.seed(args.seed)
    np.random.seed(args.seed)
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        alg = cls(config)
        alg.adapt_search_space(args.search_space, args.instance)
        t0 = time.perf_counter()
        res = alg.main_loop()
        secs = time.perf_counter() - t0

    hv = alg.hypervolume_history
    X, F = res.X, res.F
    if F is None:
        X, F = [], []
    if args.algo in ("pls", "mpls"):
        evals = alg.fn_evaluations
    else:
        evals = res.algorithm.evaluator.n_eval
    print("algo=%s instance=%s seed=%d evaluations=%d time=%.3fs front_size=%d final_hv=%.10g"
          % (args.algo, args.instance, args.seed, evals, secs, len(F), hv[-1] if len(hv) else 0.0))
    if args.trace:
        with open(args.trace, "w") as f:
            f.write("".join(l + "\n" for l in trace))
    if args.dump:
        with open(args.dump, "w") as f:
            f.write("evaluations %d\n" % evals)
            for k, h in enumerate(hv):
                f.write("H %d %s\n" % (k, bits(h)))
            for x, fv in zip(X, F):
                f.write("R %s %s %s\n" % (bits(fv[0]), bits(fv[1]), " ".join(str(int(v)) for v in np.ravel(x))))


if __name__ == "__main__":
    main()
