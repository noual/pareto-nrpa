// pymoo 0.6.1 MOEAD as configured in search_algorithms/moead.py (Das-Dennis directions,
// Tchebicheff decomposition, neighbourhood mating with probability 0.8).
#pragma once

#include "search_algorithms/ga_base.hpp"

class MOEAD : public GABase {
public:
    MOEAD(const PermutationProblem& problem, const GAConfig& cfg);

protected:
    void initialize() override;
    bool step() override;
    void set_optimum() override { opt_from_first_front(); }

    std::vector<Obj> ref_dirs_;
    std::vector<std::vector<int>> neighbors_;
    Obj ideal_{0.0, 0.0};
};
