// MOTSP as a pymoo-style permutation problem for the baselines (port of
// search_spaces/motsp/motsp_node.py::MOTSPProblem): X is a permutation of the cities, the tour
// is X followed by a return to X[0] = 0.
#pragma once

#include "common/permutation_problem.hpp"
#include "common/rng.hpp"
#include "common/types.hpp"
#include "search_spaces/motsp/motsp_instance.hpp"

class MOTSPProblem : public PermutationProblem {
public:
    explicit MOTSPProblem(const MOTSPInstance& inst) : I_(inst) {}

    int n_var() const override { return I_.n; }
    Obj evaluate(const Perm& x) const override {
        path_.assign(x.begin(), x.end());
        path_.push_back(0);
        return I_.objectives(path_, path_.size());
    }
    Perm sample(NumpyLegacyRandom& rng) const override {
        return sample_permutation_with_bias(I_.n, [&](int i, int j) { return I_.b(i, j); }, rng);
    }
    void repair(Perm& x) const override { repair_start_from_zero(x); }
    const double* reference_point() const override { return I_.nadir; }

private:
    const MOTSPInstance& I_;
    mutable Perm path_;  // scratch buffer
};
