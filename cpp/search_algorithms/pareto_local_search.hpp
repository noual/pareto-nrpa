// Port of search_algorithms/pareto_local_search.py (ParetoLocalSearch and
// MultiRestartParetoLocalSearch) on a permutation problem (swap and inversion neighbourhoods,
// position 0 kept fixed).
//
// pymoo Individuals are shared Python objects: the same individual can sit in several
// populations, and setting its "V" (visited) flag is seen everywhere. Individuals are
// therefore stored once in an arena and populations are lists of ids.
#pragma once

#include <chrono>
#include <cstdio>
#include <vector>

#include "common/fingerprint.hpp"
#include "common/pareto.hpp"
#include "common/permutation_problem.hpp"
#include "common/rng.hpp"
#include "common/types.hpp"

struct PLSConfig {
    long n_iter = 100000;   // search.n_iter (MPLS: divided by n_restarts)
    double max_time = 0.0;  // search.max_time (<= 0: 24 h)
    int n_restarts = 0;     // 0: ParetoLocalSearch; > 0: MultiRestartParetoLocalSearch
    uint64_t seed = 0;      // np.random.seed(seed)
};

class ParetoLocalSearch {
public:
    ParetoLocalSearch(const PermutationProblem& problem, const PLSConfig& cfg);

    // main_loop(): returns ids of the first non-dominated front of the final archive
    std::vector<int> main_loop();

    const Perm& X(int id) const { return arena_[id].X; }
    const Obj& F(int id) const { return arena_[id].F; }
    const std::vector<double>& hypervolume_history() const { return hv_history_; }
    // total number of evaluations (all restarts) when each hypervolume was recorded
    const std::vector<long>& hypervolume_evaluations() const { return hv_evals_; }
    long fn_evaluations() const { return fn_evaluations_; }
    long total_evaluations() const { return total_evaluations_; }
    void set_trace(std::FILE* f) { trace_ = f; }

private:
    struct Ind {
        Perm X;
        Obj F;
        signed char V = -1;  // -1: attribute never set, 0: False, 1: True
    };
    int new_ind(Perm x);
    std::vector<int> initialize();
    std::vector<int> get_neighbors(int s);
    std::vector<int> pls(const std::vector<int>& optimal_set);
    std::vector<int> mpls(const std::vector<int>& optimal_set);
    std::vector<int> first_front(const std::vector<int>& ids) const;
    bool contains_X(const std::vector<int>& ids, const Perm& x) const;
    // true if an archive member has the same objective vector (within kFTol in both objectives)
    bool contains_F(const std::vector<int>& ids, const Obj& f) const;
    double elapsed() const;

    const PermutationProblem& problem_;
    PLSConfig cfg_;
    long n_iter_;
    double max_time_;
    NumpyLegacyRandom rng_;
    std::vector<Ind> arena_;
    std::vector<int> visited_solutions_;
    long fn_evaluations_ = 0, total_evaluations_ = 0;
    std::vector<double> hv_history_;
    std::vector<long> hv_evals_;
    std::chrono::steady_clock::time_point start_;
    std::FILE* trace_ = nullptr;
};
