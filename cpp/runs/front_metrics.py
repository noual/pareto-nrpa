#!/usr/bin/env python3
"""Overall spread and spacing of the final fronts of run_all.py.

    python3 cpp/runs/front_metrics.py [--out run/results/cpp_runs_v4]

Reads OUT/fronts.csv (final front of every run) and writes into OUT/analysis/:
    front_metrics_runs.csv     one row per run: feasible, number of points used, overall spread, spacing
    front_metrics_summary.csv  per budget, group (dataset x size) and algorithm: mean over instances of the mean over
                               seeds, with a 95% hierarchical bootstrap CI (instances, then seeds), as in analyze.py

Feasible run: the final front contains at least one solution without penalty (on MO-TSPTW, a tour that respects
every time window: both objectives below the 1e6 penalty; always true on MO-TSP and MO-CVRP). The summary gives
the percentage of feasible runs (feasible_rate, in %).

Points used: the points of the run's final front that are strictly better than the hypervolume reference point in
both objectives (the points that count for the HV; infeasible MO-TSPTW tours, penalized by 1e6, are left out),
without duplicates and without points dominated by another point of the same front.

Reference front of an instance: non-dominated union of the points used by every run (all algorithms, budgets and
seeds). Its ideal z* and nadir z^nad (best and worst value of each objective on it) normalize the objectives:
f~ = (f - z*) / (z^nad - z*).

Overall spread (OS, Wu & Azarm 2001), higher is better, in [0, 1]:
    OS = prod_m [min(max f~_m, 1) - min f~_m]      (front extent relative to the reference front's extent)
    0 for a front of 0 or 1 point.
Spacing (SP, Schott 1995), lower is better (0 = evenly spaced), on normalized objectives:
    d_i = min_{j != i} sum_m |f~_m(i) - f~_m(j)|,  SP = sqrt( sum_i (d_i - mean d)^2 / (N - 1) )
    undefined (left out of the means) for fronts of fewer than 2 points.
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(REPO, "data")
ALGOS = ["Pareto-NRPA", "Pareto-MCTS", "NSGA-II", "SMS-EMOA", "MOEA/D", "PLS"]
GROUPS = [("tsptw_moo", "all", "MO-TSPTW"),
          ("motsp", "20", "MO-TSP 20"), ("motsp", "50", "MO-TSP 50"), ("motsp", "100", "MO-TSP 100"),
          ("mocvrp", "20", "MO-CVRP 20"), ("mocvrp", "50", "MO-CVRP 50"), ("mocvrp", "100", "MO-CVRP 100")]
DEFAULT_BUDGET = 100000
B = 10000
PENALTY = 1e6  # MO-TSPTW: each violated time window adds 1e6 to both objectives


def size_of(ss, inst):
    return "all" if ss == "tsptw_moo" else inst.split("_")[0]


def reference_point(ss, inst, cache={}):
    if ss not in cache:
        path = {"tsptw_moo": os.path.join(DATA, "tsptw", "SolomonTSPTW", "nadirs.json"),
                "motsp": os.path.join(DATA, "motsp", "nadirs.json"),
                "mocvrp": os.path.join(DATA, "mocvrp", "nadirs.json")}[ss]
        with open(path) as f:
            cache[ss] = json.load(f)
    return np.array(cache[ss][inst if ss == "tsptw_moo" else size_of(ss, inst)], float)


def nondominated(P):
    """Non-dominated points of P (2 objectives, minimized), without duplicates, sorted by the first objective."""
    if len(P) == 0:
        return P
    P = np.unique(P, axis=0)  # sorted by f1, then f2
    keep, best2 = [], np.inf
    for p in P:
        if p[1] < best2:
            keep.append(p)
            best2 = p[1]
    return np.array(keep)


def overall_spread(Pn):
    if len(Pn) < 2:
        return 0.0
    ext = np.minimum(Pn.max(axis=0), 1.0) - Pn.min(axis=0)
    return float(np.prod(np.clip(ext, 0.0, None)))


def spacing(Pn):
    if len(Pn) < 2:
        return np.nan
    D = np.abs(Pn[:, None, :] - Pn[None, :, :]).sum(axis=2)
    np.fill_diagonal(D, np.inf)
    d = D.min(axis=1)
    return float(np.sqrt(((d - d.mean()) ** 2).sum() / (len(d) - 1)))


def hier_boot(X, rng):
    """X: (instances, seeds), NaN allowed. Mean over instances of the mean over seeds, and its 95% CI."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        point = np.nanmean(np.nanmean(X, axis=1))
    n_i, n_s = X.shape
    boot = np.empty(B)
    for b0 in range(0, B, 1000):
        nb = min(1000, B - b0)
        ii = rng.integers(0, n_i, size=(nb, n_i))
        ss = rng.integers(0, n_s, size=(nb, n_i, n_s))
        Xi = X[ii]  # (nb, n_i, n_s)
        with warnings.catch_warnings():  # resamples where every value is NaN give NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            boot[b0:b0 + nb] = np.nanmean(np.nanmean(np.take_along_axis(Xi, ss, axis=2), axis=2), axis=1)
    return point, np.nanpercentile(boot, 2.5), np.nanpercentile(boot, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO, "run", "results", "cpp_runs_v4"))
    args = ap.parse_args()
    out = os.path.join(args.out, "analysis")
    os.makedirs(out, exist_ok=True)

    f = pd.read_csv(os.path.join(args.out, "fronts.csv"),
                    usecols=lambda c: c in ("search_space", "instance", "algorithm", "budget", "seed",
                                            "objective_1", "objective_2"),
                    dtype={"search_space": "category", "instance": "category", "algorithm": "category"})
    f["budget"] = f["budget"].fillna(DEFAULT_BUDGET).astype(int) if "budget" in f else DEFAULT_BUDGET
    runs = pd.read_csv(os.path.join(args.out, "runs.csv"), usecols=["search_space", "instance", "algorithm",
                                                                     "budget", "seed", "status"])
    runs = runs[runs.status == "ok"]
    runs["budget"] = runs["budget"].fillna(DEFAULT_BUDGET).astype(int)

    # points used by each run
    pts, feasible = {}, {}
    for (ss, inst, algo, b, seed), d in f.groupby(["search_space", "instance", "algorithm", "budget", "seed"],
                                                   observed=True, sort=False):
        P = d[["objective_1", "objective_2"]].values
        r = reference_point(ss, inst)
        feasible[(ss, inst, algo, b, seed)] = bool(np.any((P[:, 0] < PENALTY) & (P[:, 1] < PENALTY)))
        pts[(ss, inst, algo, b, seed)] = nondominated(P[(P[:, 0] < r[0]) & (P[:, 1] < r[1])])
    del f

    # reference front (ideal and nadir) of each instance
    bounds = {}
    by_inst = {}
    for k, P in pts.items():
        by_inst.setdefault((k[0], k[1]), []).append(P)
    for key, Ps in by_inst.items():
        R = nondominated(np.vstack([P for P in Ps if len(P)])) if any(len(P) for P in Ps) else np.zeros((0, 2))
        bounds[key] = (R.min(axis=0), R.max(axis=0)) if len(R) else None

    rows = []
    for (ss, inst, algo, b, seed) in runs[["search_space", "instance", "algorithm", "budget", "seed"]].itertuples(
            index=False):
        P = pts.get((ss, inst, algo, b, seed), np.zeros((0, 2)))
        bd = bounds.get((ss, inst))
        if bd is None or len(P) == 0:
            os_, sp = 0.0, np.nan
        else:
            lo, hi = bd
            Pn = (P - lo) / np.where(hi > lo, hi - lo, 1.0)
            os_, sp = overall_spread(Pn), spacing(Pn)
        rows.append({"search_space": ss, "instance": inst, "size": size_of(ss, inst), "algorithm": algo,
                     "budget": b, "seed": seed,
                     "feasible": int(feasible.get((ss, inst, algo, b, seed), False)), "n_points": len(P), "overall_spread": os_, "spacing": sp})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(os.path.join(out, "front_metrics_runs.csv"), index=False)

    rng = np.random.default_rng(12345)
    summ = []
    for b in sorted(per_run.budget.unique()):
        for (ss, size, label) in GROUPS:
            g = per_run[(per_run.budget == b) & (per_run.search_space == ss) & (per_run["size"] == size)]
            if g.empty:
                continue
            insts = sorted(g.instance.unique())
            for a in ALGOS:
                ga = g[g.algorithm == a]
                rec = {"budget": b, "group": label, "search_space": ss, "size": size, "algorithm": a,
                       "n_instances": len(insts), "n_runs": len(ga),
                       "n_runs_spacing": int(ga.spacing.notna().sum())}
                for m in ("feasible_rate", "overall_spread", "spacing"):
                    col = "feasible" if m == "feasible_rate" else m
                    X = np.stack([ga[ga.instance == i].sort_values("seed")[col].values for i in insts]).astype(float)
                    if m == "feasible_rate":
                        X = 100.0 * X
                    if np.isnan(X).all():
                        rec[m], rec[m + "_ci_low"], rec[m + "_ci_high"] = np.nan, np.nan, np.nan
                    else:
                        rec[m], rec[m + "_ci_low"], rec[m + "_ci_high"] = hier_boot(X, rng)
                summ.append(rec)
    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(out, "front_metrics_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
    print(f"wrote {out}/front_metrics_runs.csv and front_metrics_summary.csv")


if __name__ == "__main__":
    main()
