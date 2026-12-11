// pymoo 0.6.1 SMSEMOA as configured in search_algorithms/sms_emoa.py
// (LeastHypervolumeContributionSurvival, cv_and_dom_tournament, pop_size offspring per generation).
#pragma once

#include "search_algorithms/ga_base.hpp"

class SMSEMOA : public GABase {
public:
    SMSEMOA(const PermutationProblem& problem, GAConfig cfg) : GABase(problem, (cfg.n_offsprings = cfg.pop_size, cfg)) {}

protected:
    void initialize() override;
    bool step() override;
    void set_optimum() override { opt_from_first_front(); }
    void survival(std::vector<GAIndividual>& pop, int n_survive, const Obj* ideal, const Obj* nadir);
};
