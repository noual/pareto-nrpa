// MO-TSPTW as a pymoo-style permutation problem, for the baselines (NSGA-II, MOEA/D,
// SMS-EMOA, PLS/MPLS): the TSPTSWProblem evaluation, the biased permutation sampler and the
// start-from-zero repair used by search_algorithms/{nsga2,moead,sms_emoa,pareto_local_search}.py.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "common/permutation_problem.hpp"
#include "common/rng.hpp"
#include "common/types.hpp"
#include "search_spaces/tsptw/tsptw_instance.hpp"

// search_spaces/tsptw/tsptw_node.py::TSPTSWProblem._evaluate (x with a 0 appended)
inline Obj tsptw_evaluate(const TSPTWInstance& I, const Perm& x) {
    const size_t m = x.size() + 1;
    auto city = [&](size_t i) { return i < x.size() ? x[i] : 0; };
    // calculate_visit_times
    double t = 0.0;
    long nv = 0;
    if (t > static_cast<double>(I.tw_close[0])) ++nv;  // visit_times[0] = (0, 0)
    for (size_t i = 0; i + 1 < m; ++i) {
        const int prev = city(i), c = city(i + 1);
        const double departure = t + I.service[prev];
        double arrival = departure + I.tm(prev, c);
        const double wait = static_cast<double>(I.tw_open[c]) - arrival;
        if (wait > 0) arrival += wait;
        t = arrival;
        if (t > static_cast<double>(I.tw_close[c])) ++nv;
    }
    double score = 0.0, secondary = 0.0;
    for (size_t i = 0; i + 1 < m; ++i) score += I.tm(city(i), city(i + 1));
    for (size_t i = 0; i + 1 < m; ++i) secondary += I.cm(city(i), city(i + 1));
    const double pen = 1e6 * static_cast<double>(nv);
    return {score + pen, secondary + pen};
}

class TSPTWProblem : public PermutationProblem {
public:
    explicit TSPTWProblem(const TSPTWInstance& inst) : I_(inst) {}

    int n_var() const override { return I_.n; }
    Obj evaluate(const Perm& x) const override { return tsptw_evaluate(I_, x); }
    Perm sample(NumpyLegacyRandom& rng) const override {
        return sample_permutation_with_bias(I_.n, [&](int i, int j) { return I_.b(i, j); }, rng);
    }
    void repair(Perm& x) const override { repair_start_from_zero(x); }
    const double* reference_point() const override { return I_.nadir; }

private:
    const TSPTWInstance& I_;
};
