"""Bi-objective Euclidean TSP (MOTSP), as in the neural multi-objective combinatorial
optimisation benchmarks (e.g. PMOCO, Lin et al. 2022).

Each city has two 2-D coordinates drawn uniformly in [0, 1]^2. Objective k is the length of
the closed tour (starting and ending at city 0) measured with the k-th coordinates. Both
objectives are minimised. Hypervolume reference points: (20, 20), (35, 35), (65, 65) for
20, 50 and 100 cities (data/motsp/nadirs.json).

Instances: data/motsp/<n>_<i>.txt (see generate_instances.py), dataset name "<n>_<i>".

MOTSPState is the node used by MCTSAgent / ParetoNRPA (search space "motsp"); MOTSPProblem
is the pymoo problem used by NSGA-II, MOEA/D, SMS-EMOA and PLS.
"""
import copy
import json
import os
import random

import numpy as np
from pymoo.core.problem import ElementwiseProblem

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "motsp")


def euclidean_matrix(xy):
    """sqrt(dx*dx + dy*dy) for every pair (same operation order as the C++ port)."""
    dx = xy[:, 0][:, None] - xy[:, 0][None, :]
    dy = xy[:, 1][:, None] - xy[:, 1][None, :]
    return np.sqrt(dx * dx + dy * dy)


def normalized(d):
    return (d - d.min()) / (d.max() - d.min())


class MOTSPInstance:

    def __init__(self, name, data_dir=DATA_DIR):
        with open(os.path.join(data_dir, f"{name}.txt")) as f:
            n = int(f.readline())
            coords = np.array([[float(v) for v in f.readline().split()] for _ in range(n)])
        self.name = name
        self.n = n
        self.coords = coords                              # (n, 4): x1 y1 x2 y2
        self.d1 = euclidean_matrix(coords[:, 0:2])
        self.d2 = euclidean_matrix(coords[:, 2:4])
        # GNRPA bias: -10 * mean of the two normalised distances (in [-10, 0])
        self.bias = -5 * (normalized(self.d1) + normalized(self.d2))
        with open(os.path.join(data_dir, "nadirs.json")) as f:
            self.nadir = json.load(f)[str(n)]

    def objectives(self, path):
        f1 = 0.0
        f2 = 0.0
        for k in range(len(path) - 1):
            f1 += self.d1[path[k], path[k + 1]]
            f2 += self.d2[path[k], path[k + 1]]
        return f1, f2


_INSTANCES = {}


def get_instance(name):
    if name not in _INSTANCES:
        _INSTANCES[name] = MOTSPInstance(name)
    return _INSTANCES[name]


class MOTSPState:
    """Partial tour starting at city 0; a move is the next city (0 closes the tour)."""

    def __init__(self, dataset):
        self.instance = get_instance(dataset) if isinstance(dataset, str) else dataset
        self.n = self.instance.n
        self.path = [0]
        self.visited = {0}
        self.zobrist_table = None

    def __deepcopy__(self, memo):
        # the instance data is shared, only the partial solution is copied
        new = copy.copy(self)
        new.path = list(self.path)
        new.visited = set(self.visited)
        return new

    @property
    def travel_matrix(self):  # read by ParetoNRPA._code (shape[0] = number of cities)
        return self.instance.d1

    def bias_dict(self):
        return {(i, j): float(self.instance.bias[i, j]) for i in range(self.n) for j in range(self.n)}

    def is_complete(self):
        return len(self.path) >= 2 and self.path[-1] == 0 and len(self.visited) == self.n

    def get_action_tuples(self):
        if len(self.visited) == self.n:
            return [(0,)] if self.path[-1] != 0 else []
        return [(v,) for v in range(1, self.n) if v not in self.visited]

    def play_action(self, city):
        self.path.append(city)
        if city != 0:
            self.visited.add(city)

    def initialize_zobrist_table(self):
        self.zobrist_table = [random.randint(0, 2 ** 32) for _ in range(self.n)]

    def calculate_zobrist_hash(self, zobrist_table):
        h = 0
        for city in self.path:
            h ^= zobrist_table[city]
        return h

    def get_multiobjective_reward(self, api, metric, dataset, df):
        assert self.is_complete(), "Path is not complete."
        return self.instance.objectives(self.path)


class MOTSPProblem(ElementwiseProblem):
    """X is a permutation of the cities (city 0 first after StartFromZeroRepair)."""

    def __init__(self, dataset):
        self.instance = get_instance(dataset)
        self.b = self.instance.bias        # used by PermutationRandomSamplingWithBias
        self.nadir = self.instance.nadir
        n = self.instance.n
        super().__init__(n_var=n, n_obj=2, xl=0, xu=n - 1, vtype=int)

    def _evaluate(self, x, out, *args, **kwargs):
        path = [int(c) for c in x] + [0]
        out["F"] = self.instance.objectives(path)
