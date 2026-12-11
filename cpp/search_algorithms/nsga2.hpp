// pymoo 0.6.1 NSGA2 as configured in search_algorithms/nsga2.py (RankAndCrowding survival,
// binary tournament on dominance then crowding, optimum = rank 0, HV of individuals with F[0] <= 1e7).
#pragma once

#include "search_algorithms/ga_base.hpp"

class NSGA2 : public GABase {
public:
    using GABase::GABase;

protected:
    void initialize() override;
    bool step() override;
    void set_optimum() override;
    bool hv_filter(const GAIndividual& ind) const override { return ind.F[0] <= 1e7; }
    void survival(std::vector<GAIndividual>& pop, int n_survive);
};
