# Pareto-NRPA and baselines for multi-objective routing, in C++

C++17 port of

* `search_algorithms/pareto_nrpa/pareto_nrpa.py` (`PolicyManager.adapt`, `ParetoNRPA`),
* `search_algorithms/pareto_mcts.py` (`Pareto_UCT`, see "Pareto-MCTS" below),
* the baselines `search_algorithms/{nsga2,moead,sms_emoa,pareto_local_search}.py` (see below), and
* three search spaces (see "Search spaces"): the MO-TSPTW (`search_spaces/tsptw/tsptw_node.py`
  and the `tsptw_moo` set-up in `search_algorithms/mcts_agent.py`), and the bi-objective TSP
  and CVRP benchmarks (`search_spaces/motsp/`, `search_spaces/mocvrp/`).

With the same seed, the C++ program reproduces the Python run exactly: every playout
(policy index, objectives, city sequence), the hypervolume history, the final Pareto
front and the policy weights are bit-identical. `verify/` contains the tooling that checks this.

## Build and run

```bash
cd cpp
make                       # -> build/pareto_nrpa, build/pareto_mcts, build/moo_baselines (g++ >= 7, no dependency)
./build/pareto_nrpa --instance rc_201.1 --seed 0 --csv front.csv --hv-csv hv.csv
./build/pareto_nrpa --search-space motsp  --instance 50_0 --seed 0
./build/pareto_nrpa --search-space mocvrp --instance 100_3 --seed 0
```

`--search-space` is `tsptw_moo` (default), `motsp` or `mocvrp`; `--data-dir` defaults to
`../data/tsptw`, `../data/motsp` or `../data/mocvrp`.

Options (defaults are those of `run/run_tsptw_nrpa*.py`):

| option | default | Python equivalent |
|---|---|---|
| `--instance` | (required) | `DATASET` |
| `--data-dir` | `../data/tsptw` | |
| `--level` | 4 | `search.level` |
| `--n-iter` | 100000 | `search.n_iter` (iterations per level = ceil(n_iter^(1/level))) |
| `--alpha` | 0.5 | `search.nrpa_alpha` |
| `--n-policies` | 4 | `search.n_policies` |
| `--softmax-temp` | 1 | `search.softmax_temp` |
| `--max-time` | 0 (no limit) | `search.max_time` (same formula and wall-clock cut-off as Python) |
| `--seed` | 0 | `random.seed(seed); np.random.seed(seed)` |

Outputs: `--csv` (final front), `--hv-csv` (hypervolume every 1000 evaluations, i.e.
`hypervolume_history`), and the bit-level files used for verification: `--dump`, `--trace`,
`--policies`, `--dump-instance`.

Do not build with `-ffast-math`, and keep `-ffp-contract=off`. Python never fuses `a*b+c`
into an FMA, and letting the compiler do it changes results.

## Layout

The folders mirror the Python repository: algorithms never refer to a particular search space.

```
common/                     shared by everything
  types.hpp                   Obj (objective vector), Perm (permutation)
  rng.hpp                     CPython `random` and numpy legacy RandomState, draw for draw
  numpy_compat.hpp            numpy's summation order (pairwise sum), exp
  pareto.hpp                  pymoo non-dominated sorting, crowding distance, hypervolume
  permutation_problem.hpp     interface used by the baselines (pymoo Problem + Sampling + Repair)
  fingerprint.hpp             bit patterns and CRC-32 for the verification dumps/traces
  io.hpp                      file reading, nadirs.json lookup
search_spaces/
  tsptw/
    tsptw_instance.{hpp,cpp}  Solomon instance, secondary cost, GNRPA bias, nadir
    tsptw_node.hpp            TSPTWState + TSPTWNodeSpace: the search space for Pareto-NRPA
    tsptw_problem.hpp         TSPTWProblem: TSPTSWProblem evaluation, biased sampling, repair
  motsp/                      same three files for the bi-objective Euclidean TSP
  mocvrp/                     same three files for the bi-objective CVRP
search_algorithms/
  pareto_nrpa/pareto_nrpa.hpp ParetoNRPA<Space> (header-only template)
  pareto_mcts.hpp             ParetoMCTS<Space> (header-only template)
  ga_base.{hpp,cpp}           pymoo GA loop shared by NSGA-II, SMS-EMOA and MOEA/D
  nsga2.{hpp,cpp}  sms_emoa.{hpp,cpp}  moead.{hpp,cpp}
  pareto_local_search.{hpp,cpp}   PLS and MPLS
  operators/permutation.hpp   OrderCrossover, InversionMutation, insertion mutation
apps/                       command-line drivers: bind a search space to the algorithms
  pareto_nrpa_main.cpp        -> build/pareto_nrpa
  pareto_mcts_main.cpp        -> build/pareto_mcts
  moo_baselines_main.cpp      -> build/moo_baselines
verify/                     Python harnesses and comparison scripts
runs/                       full experiments: run_all.py, launch.sh (screen), analyze.py (stats + figures),
                            front_metrics.py (spread, spacing), latex_tables.py (LaTeX tables)
```

**Adding a search space.** Create `search_spaces/<name>/`, then:
- for Pareto-NRPA, write a class with the members listed at the top of
  `search_algorithms/pareto_nrpa/pareto_nrpa.hpp` (a node `State` with `legal_moves`, `play`,
  `code`, `objectives`, plus `n_codes`, `bias`, `codes_may_repeat`, ...). `MOTSPNodeSpace` is
  the simplest example. Pareto-NRPA is a template over this class, so the calls in the playout
  loop are inlined. Set `codes_may_repeat = true` if the same move code can be met twice in one
  sequence (as the depot row in the CVRP): the policy update then reads the values from before
  the sequence, as Python's `pol_prime` copy does, instead of the faster in-place path;
- for the baselines, derive from `PermutationProblem` (`evaluate`, `sample`, `repair`, ...).
  `MOTSPProblem` is the simplest example; `sample_permutation_with_bias` and
  `repair_start_from_zero` (in `common/permutation_problem.hpp`) are the sampler and repair of
  `search_algorithms/nsga2.py`. These are virtual calls; their cost is negligible next to an
  evaluation.

Then add a branch in the driver in `apps/`. For exact agreement with Python, take every random
draw from the RNG passed in, in the same order as the Python code.

## Search spaces

| `--search-space` | instances | objectives (both minimised) | HV reference point |
|---|---|---|---|
| `tsptw_moo` | Solomon `rc_2xx.y` (`data/tsptw`) | travel time, secondary cost (+1e6 per time-window violation) | `data/tsptw/SolomonTSPTW/nadirs.json` |
| `motsp` | `20_i`, `50_i`, `100_i`, i = 0..9 (`data/motsp`) | tour length in each of two coordinate spaces | (20, 20), (35, 35), (65, 65) |
| `mocvrp` | `20_i`, `50_i`, `100_i`, i = 0..9 (`data/mocvrp`) | total distance, makespan (longest route) | (30, 4), (45, 4), (80, 4) |

**MOTSP** (`search_spaces/motsp/motsp_node.py`): the bi-objective Euclidean TSP of the neural
multi-objective combinatorial optimisation literature (e.g. PMOCO). Every city has two 2-D
coordinates, uniform in [0, 1); objective k is the length of the closed tour measured with the
k-th coordinates. Pareto-NRPA moves: next unvisited city. GNRPA bias:
`-5 * (norm(d1) + norm(d2))`, with `norm(d) = (d - min) / (max - min)`, so it lies in [-10, 0] like
the MO-TSPTW bias.

**MOCVRP** (`search_spaces/mocvrp/mocvrp_node.py`): depot and n customers uniform in [0, 1)^2,
integer demands uniform in {1, ..., 9}, capacity 30 / 40 / 50 for n = 20 / 50 / 100, unlimited
vehicles. Objectives: total distance of all routes and makespan (length of the longest route).
- *Pareto-NRPA* builds the routes move by move. A move is the depot (0), which ends the current
  route and is allowed whenever the vehicle is not already at the depot, or an unvisited
  customer that still fits in the vehicle. Ending routes early trades total distance for a
  shorter makespan. GNRPA bias: `-10 * norm(dist)`.
- *Baselines* (permutation encoding): X is a giant tour, a permutation of the nodes 0..n,
  split greedily into routes: a new route starts when the next customer does not fit. A route
  is therefore only ended when capacity forces it, unlike in Pareto-NRPA's encoding.

**Instance files.** These are text files, with floats written with Python's `repr`, so Python and
C++ read bit-identical values. MOTSP: first line `n`, then one line `x1 y1 x2 y2` per city.
MOCVRP: first line `n capacity`, then `x y demand` for the depot (demand 0) and each customer.
`search_spaces/{motsp,mocvrp}/generate_instances.py` regenerates them; it is seeded, so the
output is reproducible, and `--n-instances` makes more.

**Python side.** `motsp` and `mocvrp` are also available to the Python algorithms: there is a
branch next to `tsp` in `mcts_agent.py`, `pareto_nrpa/pareto_nrpa.py`, `nsga2.py`, `moead.py`,
`sms_emoa.py` and `pareto_local_search.py`. `ParetoNRPA.result()` returns `X` as a list for
`mocvrp`, because sequences have different lengths.

## What is reproduced exactly, and how

* **RNG streams.** Python draws actions with `random.choices` (CPython MT19937, `random.seed`
  via `init_by_array`, 53-bit `random()`, `bisect` on accumulated weights). It picks the policy with
  `np.random.choice` (numpy legacy MT19937, `init_genrand` seeding, masked bounded integers).
  Both are re-implemented draw for draw, including the `random.randint(0, 2**32)` calls made
  by `initialize_zobrist_table()`. The table is unused for TSPTW but advances the RNG.
* **numpy arithmetic.** The softmax normaliser uses numpy's pairwise summation order
  (`ndarray.sum`).
* **pymoo.** Fast non-dominated sorting (with the exact index order inside fronts),
  `RankAndCrowding` crowding distances returned in *survivor* order, and the vendored
  Fonseca hypervolume, 2-D branch.
* **Quirks kept on purpose**, because they affect results:
  * `adapt` zips the optimal set with crowding distances listed in survivor (front) order.
  * The duplicate filter on the first front tests both objectives independently.
  * `adapt` computes the softmax without dividing by the temperature, while `_playout` divides.
  * `max_time > 0` applies `ceil(x^(1/level))` twice.

### The one non-bit-exact piece: `np.exp`

On CPUs with AVX512-SKX, pip builds of numpy compute float64 `exp` with Intel SVML
(`__svml_exp8_ha`). It differs from the C library's `exp` by 1 ulp on about 4–5% of inputs.
The C++ code uses the C library's `exp` (`common/numpy_compat.hpp`). Consequences:

* The **learned policy values** (internal) differ in the last bits (relative difference around 1e-14).
* The **results do not**: a sampled action could only change if `random() * total` fell
  within about 1e-16 of a cumulative-probability boundary. Over a full run of 1e5 playouts
  that has probability of order 1e-9. Every verified run below is identical.
* On machines without AVX512 (for example older cluster nodes), numpy itself uses the
  C library's `exp`, so the policy values match too.

## Verification

```bash
cd cpp && make
PYTHON=~/anaconda3/envs/moo/bin/python verify/run_one.sh /tmp/out rc_201.1 2 2500 0 --no-callback
SS=mocvrp PYTHON=~/anaconda3/envs/moo/bin/python verify/run_one.sh /tmp/out 50_0 2 2500 0 --no-callback
```

`SS` selects the search space (default `tsptw_moo`); the same applies to `verify/run_baseline.sh`.

`verify/py_reference.py` runs the **unmodified** Python `ParetoNRPA`. It stubs the unrelated
radar module (which needs torch), seeds both RNGs, and logs each playout. `verify/compare.py`
then checks that the instance data, trace, hypervolume history, final front and weights are
byte-identical, and reports how much the internal policy values differ.

## Baselines: NSGA-II, MOEA/D, SMS-EMOA, PLS, MPLS

`build/moo_baselines` ports `search_algorithms/{nsga2,moead,sms_emoa,pareto_local_search}.py`
for the three search spaces, including the parts of pymoo 0.6.1 they rely on: `minimize` loop and
termination, tournament selection, order crossover, inversion mutation, start-from-zero repair,
duplicate elimination, `RankAndCrowding`, least-HV-contribution survival (`ExactHypervolume2D`),
MOEA/D with Das-Dennis directions and Tchebicheff, and per-generation hypervolume callbacks.

```bash
./build/moo_baselines --algo nsga2   --instance rc_201.1 --seed 0 --csv front.csv --hv-csv hv.csv
./build/moo_baselines --algo moead   --instance rc_201.1          # 201 directions, 10 neighbours
./build/moo_baselines --algo smsemoa --instance rc_201.1          # pop 250, 250 offspring/gen
./build/moo_baselines --algo pls     --instance rc_201.1
./build/moo_baselines --algo mpls    --instance rc_201.1 --n-restarts 25
./build/moo_baselines --algo nsga2   --search-space mocvrp --instance 100_0
```

Defaults match `run/run_tsptw_{nsga2,moead,pls}.py` (`n_iter=100000`, population 250, 25
offspring for NSGA-II). Plots and `save_history` are not reproduced; they don't affect results.

`--mutation inversion|insertion` (NSGA-II, SMS-EMOA, MOEA/D) selects the mutation. `inversion`
(default) is pymoo's `InversionMutation`. `insertion` moves one element of the permutation to
another position. It exists only in C++, so it has no Python counterpart to verify against.

**Same-seed identity.**
- **SMS-EMOA, PLS and MPLS:** they reproduce the unmodified Python runs exactly: every
  generation's population, the HV history and the final front.
- **NSGA-II and MOEA/D:** these follow the same algorithm, with one difference, tie-breaking.
  pymoo sorts with `np.argsort(kind='quicksort')`, in `randomized_argsort` (NSGA-II's split
  front) and in MOEA/D's neighbour table. On AVX-512 machines numpy implements it with Intel's
  x86-simd-sort, which is not stable: the order of equal keys depends on that library's sorting
  networks (and differs again on AVX2-only machines). The C++ port breaks ties with a stable sort
  instead. With `verify/py_baselines.py --stable-ties`, which makes exactly that substitution in
  Python and nothing else, the Python and C++ runs are identical. Without it, the runs are
  statistically equivalent but diverge after a few generations.

```bash
PYTHON=~/anaconda3/envs/moo/bin/python verify/run_baseline.sh OUT smsemoa rc_201.1 100000 0
PYTHON=~/anaconda3/envs/moo/bin/python verify/run_baseline.sh OUT nsga2   rc_201.1 100000 0 --stable-ties --no-plot --hv-empty-zero
```

## Pareto-MCTS

`build/pareto_mcts` ports `Pareto_UCT` from `search_algorithms/pareto_mcts.py` with the defaults of
`run/run_uct_moo.py`: `--n-iter 10000` selections, `--playouts-per-selection 10` and `--C 1`.
The search space options and outputs are the same as for `pareto_nrpa`.

```bash
./build/pareto_mcts --instance rc_201.1 --seed 0 --csv front.csv --hv-csv hv.csv
SS=motsp PYTHON=~/anaconda3/envs/moo/bin/python verify/run_mcts.sh OUT 50_0 1000 0 --no-callback
```

Same-seed runs are identical to Python: every playout, the hypervolume history and the final front.
The playout bias is `b[current city, next city]`. Before the fix of 2026-12-09, Python and C++
both used the row of the last tree move for the whole playout.

## Full experiments (`runs/`)

`runs/launch.sh [run_all.py options]` starts `runs/run_all.py` in a detached screen session. It runs
every (search space, instance, algorithm, seed) combination, one process per run, on all CPUs.
Interrupted runs are redone on the next launch, and finished runs are skipped. The raw CSVs are
kept per run, then merged into `runs.csv`, `fronts.csv` and `hypervolume.csv`.
`runs/analyze.py --out DIR` writes the statistics and figures into `DIR/analysis/`.
`runs/front_metrics.py --out DIR` computes the overall spread and spacing of every final front
(`DIR/analysis/front_metrics_*.csv`), and the percentage of runs that found a feasible MO-TSPTW tour.
`runs/latex_tables.py --out DIR` then writes LaTeX tables into `DIR/analysis/latex/`:
- main-text tables (`main_tables.tex`), one per dataset, with the budgets as columns and stacked panels:
  MO-TSPTW (a) normalized hypervolume, (b) feasible-run rate; MO-TSP and MO-CVRP (a) n = 20, (b) n = 50,
  (c) n = 100. Best of each panel and budget in bold, second best underlined. `--two-column` makes them
  full-width `table*` floats;
- appendix tables (`appendix_tables.tex`): one per metric (hypervolume, overall spread, spacing), dataset and
  budget, best of each column in bold; and one per-instance normalized-hypervolume table for MO-TSPTW per
  budget (`hv_per_instance_mo-tsptw_<budget>.tex`, best of each row in bold).

`all_tables.tex` inputs both.

## Note on the Python run scripts

`ParetoNRPA.__init__` and `NSGAII`/`SMSEMOAAlgorithm.__init__` read `config.search.max_time`,
but the configs in `run/run_tsptw_nrpa*.py` and `run/run_tsptw_nsga2.py` do not define it, so they
raise `AttributeError` as they stand. The harnesses pass `max_time: 0`, meaning no time limit.

`MyCallback.notify` in `search_algorithms/nsga2.py` raises `ValueError: zero-size array to reduction
operation minimum` when no individual has `F[0] <= 1e7` (no feasible tour yet), which happens on
about half the instances. The C++ port records HV = 0 for that generation; `py_baselines.py
--hv-empty-zero` does the same in Python so those runs can be verified.
