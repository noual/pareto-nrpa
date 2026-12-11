// Shared pymoo 0.6.1 machinery for NSGA-II, SMS-EMOA and MOEA/D (genetic algorithm loop,
// mating, termination, MyCallback hypervolume), in the permutation set-up of
// search_algorithms/{nsga2,sms_emoa,moead}.py:
//   sampling  = problem.sample (PermutationRandomSamplingWithBias for the MO-TSPTW)
//   crossover = OrderCrossover (prob 0.9), mutation = InversionMutation (prob 1.0) or, with
//   --mutation insertion, insertion_mutation (C++ only)
//   repair    = problem.repair (StartFromZeroRepair), duplicates eliminated on X (NSGA-II, SMS-EMOA)
// Every numpy random draw is reproduced in the same order as pymoo.
#pragma once

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "common/fingerprint.hpp"
#include "common/pareto.hpp"
#include "common/permutation_problem.hpp"
#include "common/rng.hpp"
#include "common/types.hpp"
#include "search_algorithms/operators/permutation.hpp"

struct GAIndividual {
    Perm X;
    Obj F{0.0, 0.0};
    int rank = -1;
    double crowding = 0.0;
};

struct GAConfig {
    int pop_size = 250;        // NSGA-II / SMS-EMOA (MOEA/D: number of reference directions)
    int n_offsprings = 25;     // NSGA-II sample_size; SMS-EMOA uses pop_size (pymoo default)
    long n_max_evals = 100000; // search.n_iter
    double max_time = 0.0;     // search.max_time (> 0: time-based termination instead)
    uint64_t seed = 0;         // np.random.seed(seed)
    int moead_partitions = 200, moead_neighbors = 10;
    double moead_prob_neighbor_mating = 0.8;
    enum class Mutation { Inversion, Insertion } mutation = Mutation::Inversion;
};

class GABase {
public:
    GABase(const PermutationProblem& problem, const GAConfig& cfg);
    virtual ~GABase() = default;

    void run();
    const std::vector<GAIndividual>& optimum() const { return opt_; }
    const std::vector<double>& hypervolume_history() const { return hv_history_; }
    // number of evaluations when each hypervolume was recorded
    const std::vector<long>& hypervolume_evaluations() const { return hv_evals_; }
    long n_eval() const { return n_eval_; }
    int n_gen() const { return n_gen_; }
    void set_trace(std::FILE* f) { trace_ = f; }

protected:
    // --- algorithm specific hooks
    virtual void initialize() = 0;                 // initial infill + _initialize_advance
    virtual bool step() = 0;                       // one generation; false if mating produced nothing
    virtual void set_optimum() = 0;
    virtual bool hv_filter(const GAIndividual&) const { return true; }

    // --- shared pymoo machinery
    std::vector<GAIndividual> initialization(int n_samples, bool eliminate_duplicates);
    void evaluate(std::vector<GAIndividual>& pop);
    std::vector<Perm> crossover(const std::vector<std::pair<const Perm*, const Perm*>>& parents);
    void mutate(std::vector<Perm>& off);
    // InfillCriterion.do with tournament selection (NSGA-II / SMS-EMOA)
    template <class Compare>
    std::vector<GAIndividual> mating(int n_offsprings, Compare comp);
    void post_advance();
    void opt_from_first_front();

    const PermutationProblem& problem_;
    GAConfig cfg_;
    NumpyLegacyRandom rng_;
    std::vector<GAIndividual> pop_, opt_;
    std::vector<double> hv_history_;
    std::vector<long> hv_evals_;
    long n_eval_ = 0;
    int n_gen_ = 1;
    double perc_ = 0.0;
    bool force_termination_ = false;
    std::chrono::steady_clock::time_point start_;
    std::FILE* trace_ = nullptr;
    std::vector<int> perm_buf_;
};

template <class Compare>
std::vector<GAIndividual> GABase::mating(int n_offsprings, Compare comp) {
    std::vector<GAIndividual> off;
    int n_infills = 0;
    const int N = static_cast<int>(pop_.size());
    while (static_cast<int>(off.size()) < n_offsprings) {
        const int n_remaining = n_offsprings - static_cast<int>(off.size());
        const int n_matings = (n_remaining + 1) / 2;
        // TournamentSelection (pressure 2, two parents per mating)
        const int n_random = n_matings * 2 * 2;
        const int n_perms = (n_random + N - 1) / N;
        std::vector<int> P;
        for (int p = 0; p < n_perms; ++p) {
            rng_.permutation(N, perm_buf_);
            P.insert(P.end(), perm_buf_.begin(), perm_buf_.end());
        }
        P.resize(n_random);
        std::vector<int> S(n_matings * 2);
        for (int t = 0; t < n_matings * 2; ++t) S[t] = comp(P[2 * t], P[2 * t + 1]);
        std::vector<std::pair<const Perm*, const Perm*>> parents(n_matings);
        for (int m = 0; m < n_matings; ++m) parents[m] = {&pop_[S[2 * m]].X, &pop_[S[2 * m + 1]].X};

        std::vector<Perm> cand = crossover(parents);
        mutate(cand);
        for (auto& x : cand) problem_.repair(x);

        // DefaultDuplicateElimination: to itself, then against pop, then against off
        std::vector<Perm> kept;
        for (size_t i = 0; i < cand.size(); ++i) {
            bool dup = false;
            for (size_t j = 0; j < i && !dup; ++j) dup = cand[j] == cand[i];
            if (!dup) kept.push_back(cand[i]);
        }
        std::vector<Perm> kept2;
        for (auto& x : kept) {
            bool dup = false;
            for (const auto& ind : pop_) if (ind.X == x) { dup = true; break; }
            if (!dup) for (const auto& ind : off) if (ind.X == x) { dup = true; break; }
            if (!dup) kept2.push_back(std::move(x));
        }
        if (static_cast<int>(off.size() + kept2.size()) > n_offsprings) kept2.resize(n_remaining);
        for (auto& x : kept2) { GAIndividual ind; ind.X = std::move(x); off.push_back(std::move(ind)); }
        if (++n_infills >= 100) break;
    }
    return off;
}
