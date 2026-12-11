#include "search_algorithms/nsga2.hpp"

#include <algorithm>
#include <numeric>

// RankAndCrowding._do; the split front is ordered by randomized_argsort (random
// permutation, then sort by crowding). Ties are broken with a stable sort, which is
// where this port departs from numpy's (unstable, SIMD) argsort; see README.
void NSGA2::survival(std::vector<GAIndividual>& pop, int n_survive) {
    n_survive = std::min(n_survive, static_cast<int>(pop.size()));
    auto get = [&](int i) -> const Obj& { return pop[i].F; };
    auto fronts = pareto::fast_nds(static_cast<int>(pop.size()), get);
    {   // n_stop_if_ranked
        size_t n_ranked = 0, k = 0;
        for (; k < fronts.size(); ++k) { n_ranked += fronts[k].size(); if (static_cast<int>(n_ranked) >= n_survive) { ++k; break; } }
        fronts.resize(std::min(k, fronts.size()));
    }
    std::vector<int> survivors;
    for (size_t k = 0; k < fronts.size(); ++k) {
        const auto& front = fronts[k];
        std::vector<Obj> Ff;
        for (int i : front) Ff.push_back(pop[i].F);
        const std::vector<double> cd = pareto::crowding_distance(Ff);
        std::vector<int> I(front.size());
        std::iota(I.begin(), I.end(), 0);
        if (static_cast<int>(survivors.size() + front.size()) > n_survive) {
            const int n_remove = static_cast<int>(survivors.size() + front.size()) - n_survive;
            std::vector<int> P;
            rng_.permutation(front.size(), P);
            std::vector<int> order(front.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cd[P[a]] < cd[P[b]]; });
            for (size_t t = 0; t < order.size(); ++t) I[t] = P[order[t]];
            std::reverse(I.begin(), I.end());
            I.resize(I.size() - n_remove);
        }
        for (size_t j = 0; j < front.size(); ++j) { pop[front[j]].rank = static_cast<int>(k); pop[front[j]].crowding = cd[j]; }
        for (int t : I) survivors.push_back(front[t]);
    }
    std::vector<GAIndividual> next;
    next.reserve(survivors.size());
    for (int i : survivors) next.push_back(pop[i]);
    pop.swap(next);
}

void NSGA2::initialize() {
    pop_ = initialization(cfg_.pop_size, true);
    evaluate(pop_);
    survival(pop_, static_cast<int>(pop_.size()));
}

bool NSGA2::step() {
    // binary_tournament, 'comp_by_dom_and_crowding'
    auto comp = [&](int a, int b) -> int {
        const int rel = pareto::relation(pop_[a].F, pop_[b].F);
        if (rel == 1) return a;
        if (rel == -1) return b;
        if (pop_[a].crowding > pop_[b].crowding) return a;
        if (pop_[a].crowding < pop_[b].crowding) return b;
        return rng_.choice_index(2) == 0 ? a : b;
    };
    std::vector<GAIndividual> off = mating(cfg_.n_offsprings, comp);
    if (off.empty()) { survival(pop_, cfg_.pop_size); return false; }
    evaluate(off);
    for (auto& o : off) pop_.push_back(std::move(o));
    survival(pop_, cfg_.pop_size);
    return true;
}

void NSGA2::set_optimum() {
    opt_.clear();
    for (const auto& ind : pop_) if (ind.rank == 0) opt_.push_back(ind);
}
