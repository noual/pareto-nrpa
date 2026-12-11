// MOCVRP as a pymoo-style permutation problem for the baselines (port of
// search_spaces/mocvrp/mocvrp_node.py::MOCVRPProblem): X is a permutation of the tokens 0..2n-1
// (giant tour with route separators): the depot 0, the customers 1..n and n-1 separators
// n+1..2n-1. A separator closes the current route; a route also ends when the next customer does
// not fit (MOCVRPInstance::split), so any number of routes from 1 to n can be encoded.
#pragma once

#include <vector>

#include "common/permutation_problem.hpp"
#include "common/rng.hpp"
#include "common/types.hpp"
#include "search_spaces/mocvrp/mocvrp_instance.hpp"

class MOCVRPProblem : public PermutationProblem {
public:
    explicit MOCVRPProblem(const MOCVRPInstance& inst) : I_(inst) {}

    int n_var() const override { return I_.n_nodes + I_.n - 1; }
    Obj evaluate(const Perm& x) const override {
        I_.split(x, path_);
        return I_.objectives(path_, path_.size());
    }
    Perm sample(NumpyLegacyRandom& rng) const override {
        // a separator token is a visit of the depot
        return sample_permutation_with_bias(n_var(), [&](int i, int j) { return I_.b(node(i), node(j)); }, rng);
    }
    void repair(Perm& x) const override { repair_start_from_zero(x); }
    const double* reference_point() const override { return I_.nadir; }

private:
    int node(int token) const { return token > I_.n ? 0 : token; }
    const MOCVRPInstance& I_;
    mutable std::vector<int> path_;  // scratch buffer
};
