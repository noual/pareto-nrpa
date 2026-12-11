// Interface between the permutation-based baselines (NSGA-II, MOEA/D, SMS-EMOA, PLS/MPLS)
// and a search space. It plays the role of the pymoo Problem plus the Sampling and Repair
// objects that search_algorithms/{nsga2,moead,sms_emoa,pareto_local_search}.py pass to pymoo.
//
// A new search space implements this class (see search_spaces/tsptw/tsptw_problem.hpp).
// Every random draw must come from the NumpyLegacyRandom passed in, so that the draws stay
// in the same order as in Python.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "common/numpy_compat.hpp"
#include "common/rng.hpp"
#include "common/types.hpp"

class PermutationProblem {
public:
    virtual ~PermutationProblem() = default;

    // Length of a solution (pymoo n_var)
    virtual int n_var() const = 0;
    // Problem._evaluate for one solution (both objectives minimised)
    virtual Obj evaluate(const Perm& x) const = 0;
    // Sampling._do for one sample
    virtual Perm sample(NumpyLegacyRandom& rng) const = 0;
    // Repair._do for one solution (in place)
    virtual void repair(Perm& x) const = 0;
    // Reference point of the hypervolume
    virtual const double* reference_point() const = 0;
};

// search_algorithms/nsga2.py::PermutationRandomSamplingWithBias._do for one sample: start at 0,
// then draw the next element among the remaining ones with probability proportional to
// exp(bias(last, next)) (np.random.choice with p).
template <class Bias>
Perm sample_permutation_with_bias(int n, Bias bias, NumpyLegacyRandom& rng) {
    Perm x(n, 0);
    std::vector<int> unvisited;
    for (int u = 1; u < n; ++u) unvisited.push_back(u);
    std::vector<double> p, cdf;
    int last = 0;
    for (int j = 1; j < n; ++j) {
        p.resize(unvisited.size());
        for (size_t a = 0; a < unvisited.size(); ++a) p[a] = npc::exp(bias(last, unvisited[a]));
        const double s = npc::sum(p.data(), static_cast<std::ptrdiff_t>(p.size()));
        for (double& v : p) v = v / s;
        const size_t idx = rng.choice_p(p.data(), p.size(), cdf);
        const int next = unvisited[idx];
        x[j] = next;
        unvisited.erase(unvisited.begin() + static_cast<std::ptrdiff_t>(idx));
        last = next;
    }
    return x;
}

// StartFromZeroRepair (search_algorithms/nsga2.py): rotate so that 0 comes first
inline void repair_start_from_zero(Perm& x) {
    auto it = std::find(x.begin(), x.end(), 0);
    std::rotate(x.begin(), it, x.end());
}
