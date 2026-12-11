#!/usr/bin/env python3
"""Run all the C++ experiments and collect every output in CSV files.

Every (search space, instance, algorithm, [budget,] seed) combination, one process per run, run in
parallel on all the CPUs of the machine. Defaults: Pareto-NRPA, Pareto-MCTS, NSGA-II, SMS-EMOA,
MOEA/D and PLS, on all MO-TSPTW (31), MOTSP (30) and MOCVRP (30) instances, seeds 0..29, with the
default budgets of the binaries (100,000 evaluations / playouts).

--budgets B1 B2 ... runs every combination once per budget (evaluations / playouts):
    Pareto-NRPA  --n-iter B (level 4: ceil(B^(1/4)) iterations per level, i.e. that number^4 playouts)
    Pareto-MCTS  --n-iter B/10 selections x 10 playouts
    NSGA-II, SMS-EMOA, MOEA/D, PLS  --n-iter B evaluations
--ga-mutation inversion|insertion, or per search space: tsptw_moo=insertion,motsp=inversion,...

Usage (normally through launch.sh, inside screen):
    python3 cpp/runs/run_all.py [--out DIR] [-j N] [--seeds 0-29] [--algorithms ...]
    python3 cpp/runs/run_all.py --dry-run          # list the jobs and the time estimate
    python3 cpp/runs/run_all.py --merge-only       # rebuild the merged CSVs

Outputs (OUT defaults to run/results/cpp_runs):
    OUT/runs/<search_space>/<instance>/<algorithm>/[budget_<B>/]seed_<k>/
        front.csv, hv.csv       raw CSVs written by the binary
        stdout.txt, stderr.txt
        run.json                command, host, start/end time, wall time, peak memory, exit code
      A run directory only appears once the run has succeeded (it is written as seed_<k>.tmp and
      renamed at the end), so interrupted runs are resumed by launching it again: finished
      runs are skipped. Failed runs are kept as seed_<k>.failed and are retried on the next launch.
    OUT/runs.csv          one row per run (status, time, evaluations, front size, final HV, ...)
    OUT/fronts.csv        final Pareto fronts: one row per point
    OUT/hypervolume.csv   anytime hypervolume: one row per recorded point (--hv-max-points N keeps at most
                          N evenly spaced records per run, always the first and last; the per-run hv.csv
                          files keep every record)
    OUT/launches.jsonl     configuration, host, CPU, compiler, binary checksums
    OUT/progress.log      progress and failures, with timestamps
The merged CSVs are rebuilt from the run directories at the end (and with --merge-only).
"""
import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CPP = os.path.dirname(HERE)
REPO = os.path.dirname(CPP)
DATA = os.path.join(REPO, "data")

SEARCH_SPACES = {
    # name: (data folder, instance list)
    "tsptw_moo": ("tsptw", lambda: sorted(os.path.basename(p)[:-4]
                                          for p in glob.glob(os.path.join(DATA, "tsptw", "SolomonTSPTW", "rc_*.txt")))),
    "motsp": ("motsp", lambda: [f"{n}_{i}" for n in (20, 50, 100) for i in range(10)]),
    "mocvrp": ("mocvrp", lambda: [f"{n}_{i}" for n in (20, 50, 100) for i in range(10)]),
}

ALGORITHMS = {
    # name in the CSVs: (binary, extra arguments)
    "Pareto-NRPA": ("pareto_nrpa", []),
    "Pareto-MCTS": ("pareto_mcts", []),
    "NSGA-II": ("moo_baselines", ["--algo", "nsga2"]),
    "SMS-EMOA": ("moo_baselines", ["--algo", "smsemoa"]),
    "MOEA/D": ("moo_baselines", ["--algo", "moead"]),
    "PLS": ("moo_baselines", ["--algo", "pls"]),
    "MPLS": ("moo_baselines", ["--algo", "mpls"]),
}
GA_ALGORITHMS = {"NSGA-II", "SMS-EMOA", "MOEA/D"}
DEFAULT_ALGORITHMS = ["Pareto-NRPA", "Pareto-MCTS", "NSGA-II", "SMS-EMOA", "MOEA/D", "PLS"]

RUN_FIELDS = ["search_space", "instance", "algorithm", "budget", "seed", "status", "exit_code", "wall_time_s", "algo_time_s",
              "evaluations", "front_size", "final_hv", "max_rss_mb", "host", "started", "finished", "command"]
FRONT_FIELDS = ["search_space", "instance", "algorithm", "budget", "seed", "point", "objective_1", "objective_2", "policy",
                "sequence"]
HV_FIELDS = ["search_space", "instance", "algorithm", "budget", "seed", "index", "evaluations", "hypervolume"]

_stop = threading.Event()
_children = set()
_children_lock = threading.Lock()
_log_lock = threading.Lock()


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def log(out, msg):
    line = f"[{now()}] {msg}"
    with _log_lock:
        print(line, flush=True)
        with open(os.path.join(out, "progress.log"), "a") as f:
            f.write(line + "\n")


def safe(name):
    return name.replace("/", "")  # MOEA/D -> MOEAD in paths


def run_dir(out, job):
    ss, inst, algo, budget, seed = job
    parts = [out, "runs", ss, inst, safe(algo)] + ([f"budget_{budget}"] if budget else []) + [f"seed_{seed}"]
    return os.path.join(*parts)


def budget_args(algo, budget):
    if not budget:
        return []
    if algo == "Pareto-MCTS":
        return ["--n-iter", str(budget // 10)]  # 10 playouts per selection
    return ["--n-iter", str(budget)]


def parse_mutation(text):
    """'insertion' -> same for every search space; 'tsptw_moo=insertion,motsp=inversion' -> per space."""
    if "=" not in text:
        m = {ss: text for ss in SEARCH_SPACES}
    else:
        m = {ss: "inversion" for ss in SEARCH_SPACES}
        for part in text.split(","):
            k, v = part.split("=")
            if k not in SEARCH_SPACES:
                raise SystemExit(f"--ga-mutation: unknown search space {k}")
            m[k] = v
    for v in m.values():
        if v not in ("inversion", "insertion"):
            raise SystemExit(f"--ga-mutation: unknown mutation {v}")
    return m


def size_of(ss, inst):
    return "all" if ss == "tsptw_moo" else inst.split("_")[0]


def load_estimates():
    """Mean wall time (s) of one run per (search space, size, algorithm), measured with one seed."""
    path = os.path.join(HERE, "timings.csv")
    est = {}
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f):
                est[(r["search_space"], r["size"], r["algorithm"])] = float(r["mean_wall_time_s"])
    return est


def estimate(est, job):
    ss, inst, algo, budget, _ = job
    return est.get((ss, size_of(ss, inst), algo), 10.0) * ((budget or 100000) / 100000)


def parse_stdout(text):
    fields = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            fields[k] = v
    return fields


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def run_job(job, out, bin_dir, nice, ga_mutation):
    if _stop.is_set():
        return "skipped"
    ss, inst, algo, budget, seed = job
    final = run_dir(out, job)
    tmp, failed = final + ".tmp", final + ".failed"
    for d in (tmp, failed):
        if os.path.exists(d):
            shutil.rmtree(d)
    os.makedirs(tmp)
    binary, extra = ALGORITHMS[algo]
    if algo in GA_ALGORITHMS:
        extra = extra + ["--mutation", ga_mutation[ss]]
    extra = extra + budget_args(algo, budget)
    cmd = [os.path.join(bin_dir, binary)] + extra + [
        "--search-space", ss, "--instance", inst, "--data-dir", os.path.join(DATA, SEARCH_SPACES[ss][0]),
        "--seed", str(seed), "--csv", os.path.join(tmp, "front.csv"), "--hv-csv", os.path.join(tmp, "hv.csv")]
    started, t0 = now(), time.perf_counter()
    with open(os.path.join(tmp, "stdout.txt"), "w") as fo, open(os.path.join(tmp, "stderr.txt"), "w") as fe:
        p = subprocess.Popen(cmd, stdout=fo, stderr=fe, cwd=CPP,
                             preexec_fn=(lambda: os.nice(nice)) if nice else None)
        with _children_lock:
            _children.add(p)
        _, status, rusage = os.wait4(p.pid, 0)
        with _children_lock:
            _children.discard(p)
    wall = time.perf_counter() - t0
    code = os.waitstatus_to_exitcode(status)
    with open(os.path.join(tmp, "stdout.txt")) as f:
        fields = parse_stdout(f.read())
    meta = {"search_space": ss, "instance": inst, "algorithm": algo, "budget": budget, "seed": seed,
            "command": [c.replace(tmp, final) for c in cmd],
            "host": socket.gethostname(), "started": started, "finished": now(), "wall_time_s": round(wall, 3),
            "max_rss_mb": round(rusage.ru_maxrss / 1024, 1), "exit_code": code, "stdout_fields": fields}
    with open(os.path.join(tmp, "run.json"), "w") as f:
        json.dump(meta, f, indent=1)
    ok = code == 0 and os.path.exists(os.path.join(tmp, "front.csv")) and os.path.exists(os.path.join(tmp, "hv.csv"))
    if ok:
        os.rename(tmp, final)
        return "ok"
    if _stop.is_set():  # killed by us: not a failure, redone on the next launch
        shutil.rmtree(tmp)
        return "skipped"
    os.rename(tmp, failed)
    if True:
        with open(os.path.join(failed, "stderr.txt")) as f:
            err = f.read().strip().splitlines()[-1:] or [""]
        log(out, f"FAILED {ss} {inst} {algo} budget {budget} seed {seed} (exit {code}): {err[0]}")
    return "failed"


def thin(rows, max_points):
    if not max_points or len(rows) <= max_points:
        return rows
    keep = sorted({round(i * (len(rows) - 1) / (max_points - 1)) for i in range(max_points)})
    return [rows[i] for i in keep]


def merge(out, hv_max_points=0):
    """Rebuild runs.csv, fronts.csv and hypervolume.csv from the run directories."""
    metas = []
    for path in glob.glob(os.path.join(out, "runs", "**", "seed_*", "run.json"), recursive=True):
        d = os.path.dirname(path)
        if d.endswith(".tmp"):
            continue
        with open(path) as f:
            m = json.load(f)
        m["_dir"], m["_status"] = d, ("failed" if d.endswith(".failed") else "ok")
        metas.append(m)
    metas.sort(key=lambda m: (m["search_space"], m["instance"], m["algorithm"], m.get("budget") or 0, m["seed"]))
    tmp_paths = {k: os.path.join(out, k + ".csv.tmp") for k in ("runs", "fronts", "hypervolume")}
    with open(tmp_paths["runs"], "w", newline="") as fr, open(tmp_paths["fronts"], "w", newline="") as ff, \
            open(tmp_paths["hypervolume"], "w", newline="") as fh:
        wr, wf, wh = (csv.DictWriter(fr, RUN_FIELDS), csv.DictWriter(ff, FRONT_FIELDS),
                      csv.DictWriter(fh, HV_FIELDS))
        wr.writeheader(), wf.writeheader(), wh.writeheader()
        for m in metas:
            key = {"search_space": m["search_space"], "instance": m["instance"], "algorithm": m["algorithm"],
                   "budget": m.get("budget") or "", "seed": m["seed"]}
            fields = m.get("stdout_fields", {})
            wr.writerow({**key, "status": m["_status"], "exit_code": m["exit_code"], "wall_time_s": m["wall_time_s"],
                         "algo_time_s": fields.get("time", "").rstrip("s"),
                         "evaluations": fields.get("evaluations", fields.get("playouts", "")),
                         "front_size": fields.get("front_size", ""), "final_hv": fields.get("final_hv", ""),
                         "max_rss_mb": m["max_rss_mb"], "host": m["host"], "started": m["started"],
                         "finished": m["finished"], "command": " ".join(m["command"])})
            if m["_status"] != "ok":
                continue
            with open(os.path.join(m["_dir"], "front.csv")) as f:
                for i, r in enumerate(csv.DictReader(f)):
                    wf.writerow({**key, "point": i, "objective_1": r["objective_1"], "objective_2": r["objective_2"],
                                 "policy": r.get("policy", ""), "sequence": r["sequence"]})
            with open(os.path.join(m["_dir"], "hv.csv")) as f:
                for r in thin(list(csv.DictReader(f)), hv_max_points):
                    wh.writerow({**key, "index": r["index"], "evaluations": r["evaluations"],
                                 "hypervolume": r["hypervolume"]})
    for k, p in tmp_paths.items():
        os.replace(p, os.path.join(out, k + ".csv"))
    n_ok = sum(m["_status"] == "ok" for m in metas)
    return n_ok, len(metas) - n_ok


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds += list(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO, "run", "results", "cpp_runs"))
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count(), help="parallel runs (default: all CPUs)")
    ap.add_argument("--seeds", default="0-29", help="e.g. 0-29 or 0,1,5-9")
    ap.add_argument("--algorithms", nargs="+", default=DEFAULT_ALGORITHMS, choices=list(ALGORITHMS))
    ap.add_argument("--search-spaces", nargs="+", default=list(SEARCH_SPACES), choices=list(SEARCH_SPACES))
    ap.add_argument("--instances", nargs="+", help="restrict to these instance names")
    ap.add_argument("--bin-dir", help="default: cpp/build/<hostname>, built with make if needed")
    ap.add_argument("--no-build", action="store_true", help="do not run make")
    ap.add_argument("--ga-mutation", default="inversion",
                    help="mutation of NSGA-II, SMS-EMOA and MOEA/D (moo_baselines --mutation): inversion, "
                         "insertion, or per search space, e.g. tsptw_moo=insertion,motsp=inversion,mocvrp=inversion")
    ap.add_argument("--budgets", nargs="+", type=int,
                    help="evaluation budgets (e.g. 10000 100000 1000000); default: the binaries' defaults")
    ap.add_argument("--hv-max-points", type=int, default=0,
                    help="at most this many HV records per run in the merged hypervolume.csv (0: all)")
    ap.add_argument("--nice", type=int, default=0, help="niceness of the runs (be kind to shared machines)")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and the time estimate, run nothing")
    ap.add_argument("--merge-only", action="store_true", help="only rebuild the merged CSV files")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    if args.merge_only:
        ok, failed = merge(out, args.hv_max_points)
        print(f"merged {ok} successful runs ({failed} failed) into {out}")
        return

    seeds = parse_seeds(args.seeds)
    ga_mutation = parse_mutation(args.ga_mutation)
    budgets = args.budgets or [None]
    jobs = []
    for ss in args.search_spaces:
        for inst in SEARCH_SPACES[ss][1]():
            if args.instances and inst not in args.instances:
                continue
            for algo in args.algorithms:
                for budget in budgets:
                    for seed in seeds:
                        jobs.append((ss, inst, algo, budget, seed))
    est = load_estimates()
    jobs.sort(key=lambda j: -estimate(est, j))  # longest first: better load balance
    todo = [j for j in jobs if not os.path.exists(os.path.join(run_dir(out, j), "run.json"))]
    cpu_s = sum(estimate(est, j) for j in todo)
    longest = max((estimate(est, j) for j in todo), default=0)
    wall_s = max(cpu_s / max(args.jobs, 1), longest)
    print(f"{len(jobs)} runs in total, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    print(f"estimated {cpu_s / 3600:.1f} CPU-hours, about {wall_s / 3600:.2f} h on {args.jobs} parallel runs "
          f"(per-run times measured on ourasi; scale by the relative core speed)")
    if args.dry_run:
        for j in todo[:20]:
            print("  ", *j, f"~{estimate(est, j):.1f}s")
        if len(todo) > 20:
            print(f"   ... ({len(todo) - 20} more)")
        return

    host = socket.gethostname()
    bin_dir = os.path.abspath(args.bin_dir or os.path.join(CPP, "build", host))
    if not args.no_build:
        subprocess.run(["make", "-C", CPP, f"BUILD={bin_dir}", "-j", "3"], check=True)
    for b in {ALGORITHMS[a][0] for a in args.algorithms}:
        if not os.access(os.path.join(bin_dir, b), os.X_OK):
            sys.exit(f"missing binary {os.path.join(bin_dir, b)}")

    # stale temporary directories from an interrupted launch
    for d in glob.glob(os.path.join(out, "runs", "**", "seed_*.tmp"), recursive=True):
        shutil.rmtree(d)

    cpu = ""
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "")
    cxx = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
    with open(os.path.join(out, "launches.jsonl"), "a") as f:  # one JSON object per launch
        f.write(json.dumps({
            "launched": now(), "host": host, "cpu": cpu, "n_cpus": os.cpu_count(), "parallel_runs": args.jobs,
            "compiler": cxx[0] if cxx else "", "platform": platform.platform(), "bin_dir": bin_dir,
            "binaries": {b: sha256(os.path.join(bin_dir, b)) for b in {ALGORITHMS[a][0] for a in args.algorithms}},
            "seeds": seeds, "ga_mutation": ga_mutation, "budgets_evaluations": args.budgets,
            "hv_max_points": args.hv_max_points, "algorithms": args.algorithms, "search_spaces": args.search_spaces,
            "mocvrp_baseline_encoding": "giant tour + n-1 route separators (any number of routes)",
            "pls": "archive keeps one solution per objective vector (tolerance 1e-9); stops exactly at the budget",
            "instances": args.instances, "n_runs": len(jobs), "n_todo": len(todo),
            "budgets": "per budget B (default 100000): Pareto-NRPA level 4, --n-iter B; Pareto-MCTS --n-iter B/10 "
                       "x 10 playouts, C = 1; NSGA-II, SMS-EMOA, MOEA/D, PLS --n-iter B evaluations (pop 250, "
                       "25 offspring for NSGA-II)"}) + "\n")

    def on_signal(signum, frame):
        if not _stop.is_set():
            _stop.set()
            log(out, f"signal {signum}: stopping, unfinished runs will be redone on the next launch")
            with _children_lock:
                for p in list(_children):
                    p.terminate()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGHUP, on_signal)

    log(out, f"start: {len(todo)} runs on {host} ({cpu}), {args.jobs} in parallel, binaries in {bin_dir}")
    counts = {"ok": 0, "failed": 0, "skipped": 0}
    done_est, t_start, last_report = 0.0, time.time(), 0.0
    lock = threading.Lock()

    def task(job):
        nonlocal done_est, last_report
        r = run_job(job, out, bin_dir, args.nice, ga_mutation)
        with lock:
            counts[r] += 1
            done_est += estimate(est, job)
            n = counts["ok"] + counts["failed"]
            if time.time() - last_report > 60 or n == len(todo):
                last_report = time.time()
                elapsed = time.time() - t_start
                frac = done_est / cpu_s if cpu_s else 1.0
                eta = elapsed * (1 - frac) / frac if frac > 0 else float("nan")
                log(out, f"{n}/{len(todo)} runs done ({counts['failed']} failed), elapsed "
                         f"{elapsed / 60:.1f} min, about {eta / 60:.1f} min left")

    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(task, todo))

    ok, failed = merge(out, args.hv_max_points)
    log(out, f"finished: {counts['ok']} ok, {counts['failed']} failed, {counts['skipped']} interrupted this launch; merged CSVs: {ok} runs ok, "
             f"{failed} failed (relaunch to retry them) -> {out}")
    sys.exit(1 if counts["failed"] or _stop.is_set() else 0)


if __name__ == "__main__":
    main()
