#include "search_algorithms/sms_emoa.hpp"

#include <algorithm>
#include <numeric>

// LeastHypervolumeContributionSurvival._do with ExactHypervolume2D
void SMSEMOA::survival(std::vector<GAIndividual>& pop, int n_survive, const Obj* ideal_in, const Obj* nadir_in) {
    n_survive = std::min(n_survive, static_cast<int>(pop.size()));
    Obj ideal, nadir;
    if (ideal_in) ideal = *ideal_in;
    else for (int m = 0; m < 2; ++m) { ideal[m] = pop[0].F[m]; for (const auto& p : pop) ideal[m] = std::min(ideal[m], p.F[m]); }
    if (nadir_in) nadir = *nadir_in;
    else for (int m = 0; m < 2; ++m) { nadir[m] = pop[0].F[m]; for (const auto& p : pop) nadir[m] = std::max(nadir[m], p.F[m]); }

    auto get = [&](int i) -> const Obj& { return pop[i].F; };
    auto fronts = pareto::fast_nds(static_cast<int>(pop.size()), get);
    {
        size_t n_ranked = 0, k = 0;
        for (; k < fronts.size(); ++k) { n_ranked += fronts[k].size(); if (static_cast<int>(n_ranked) >= n_survive) { ++k; break; } }
        fronts.resize(std::min(k, fronts.size()));
    }
    std::vector<int> survivors;
    const double ref = 1.0 + 10.0;
    for (size_t k = 0; k < fronts.size(); ++k) {
        std::vector<int> front = fronts[k];
        for (int i : front) pop[i].rank = static_cast<int>(k);
        if (survivors.size() + front.size() > static_cast<size_t>(n_survive)) {
            // normalize(F, ideal, nadir) (ZeroToOneNormalization)
            std::vector<Obj> F;
            for (int i : front) {
                Obj f = pop[i].F;
                for (int m = 0; m < 2; ++m) {
                    if (ideal[m] == nadir[m]) f[m] = f[m] - ideal[m];  // xu set to nan -> "xl only"
                    else f[m] = (f[m] - ideal[m]) / (nadir[m] - ideal[m]);
                }
                F.push_back(f);
            }
            std::vector<int> I;
            std::vector<double> hvc;
            while (survivors.size() + front.size() > static_cast<size_t>(n_survive)) {
                const size_t n = F.size();
                std::vector<Obj> C(n);
                for (size_t i = 0; i < n; ++i) C[i] = {std::min(ref, F[i][0]), std::min(ref, F[i][1])};
                I.resize(n);
                std::iota(I.begin(), I.end(), 0);
                // np.lexsort((-F[:, 1], F[:, 0])): by F0, then by -F1 (stable)
                std::stable_sort(I.begin(), I.end(), [&](int a, int b) {
                    if (C[a][0] < C[b][0]) return true;
                    if (C[b][0] < C[a][0]) return false;
                    return -C[a][1] < -C[b][1];
                });
                hvc.assign(n, 0.0);
                for (size_t t = 0; t < n; ++t) {
                    const double v_t1 = (t == 0) ? ref : C[I[t - 1]][1];                 // V[t, 1]
                    const double v_t1_next = C[I[t]][1];                                   // V[t+1, 1]
                    const double v_next_next0 = (t + 1 < n) ? C[I[t + 1]][0] : ref;        // V[t+2, 0]
                    const double v_next0 = C[I[t]][0];                                     // V[t+1, 0]
                    hvc[I[t]] = (v_t1 - v_t1_next) * (v_next_next0 - v_next0);
                }
                size_t kmin = 0;
                for (size_t i = 1; i < n; ++i) if (hvc[i] < hvc[kmin]) kmin = i;
                F.erase(F.begin() + static_cast<std::ptrdiff_t>(kmin));
                front.erase(front.begin() + static_cast<std::ptrdiff_t>(kmin));
            }
        }
        survivors.insert(survivors.end(), front.begin(), front.end());
    }
    std::vector<GAIndividual> next;
    next.reserve(survivors.size());
    for (int i : survivors) next.push_back(pop[i]);
    pop.swap(next);
}

void SMSEMOA::initialize() {
    pop_ = initialization(cfg_.pop_size, true);
    evaluate(pop_);
    survival(pop_, static_cast<int>(pop_.size()), nullptr, nullptr);
}

bool SMSEMOA::step() {
    Obj ideal, nadir;
    for (int m = 0; m < 2; ++m) {
        ideal[m] = nadir[m] = pop_[0].F[m];
        for (const auto& p : pop_) { ideal[m] = std::min(ideal[m], p.F[m]); nadir[m] = std::max(nadir[m], p.F[m]); }
        nadir[m] = nadir[m] + 1e-32;
    }
    // cv_and_dom_tournament
    auto comp = [&](int a, int b) -> int {
        const int rel = pareto::relation(pop_[a].F, pop_[b].F);
        if (rel == 1) return a;
        if (rel == -1) return b;
        return rng_.choice_index(2) == 0 ? a : b;
    };
    std::vector<GAIndividual> off = mating(cfg_.n_offsprings, comp);
    if (off.empty()) { survival(pop_, cfg_.pop_size, &ideal, &nadir); return false; }
    evaluate(off);
    for (auto& o : off) pop_.push_back(std::move(o));
    survival(pop_, cfg_.pop_size, &ideal, &nadir);
    return true;
}
