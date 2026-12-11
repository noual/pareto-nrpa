#include "search_algorithms/moead.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

MOEAD::MOEAD(const PermutationProblem& problem, const GAConfig& cfg) : GABase(problem, cfg) {
    // get_reference_directions("uniform", 2, n_partitions) (Das-Dennis)
    const int P = cfg.moead_partitions;
    for (int i = 0; i <= P; ++i)
        ref_dirs_.push_back({1.0 * i / (1.0 * P), (P - i) / (1.0 * P)});
    const int N = static_cast<int>(ref_dirs_.size());
    // neighbors = argsort(cdist(ref_dirs, ref_dirs))[:, :n_neighbors]  (stable ties, see README)
    neighbors_.resize(N);
    std::vector<double> d(N);
    std::vector<int> idx(N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            const double d0 = ref_dirs_[i][0] - ref_dirs_[j][0], d1 = ref_dirs_[i][1] - ref_dirs_[j][1];
            double s = 0.0;
            s += d0 * d0;
            s += d1 * d1;
            d[j] = std::sqrt(s);
        }
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return d[a] < d[b]; });
        neighbors_[i].assign(idx.begin(), idx.begin() + std::min(cfg.moead_neighbors, N));
    }
    cfg_.pop_size = N;
}

void MOEAD::initialize() {
    pop_ = initialization(cfg_.pop_size, false);
    evaluate(pop_);
    ideal_ = pop_[0].F;
    for (const auto& p : pop_) for (int m = 0; m < 2; ++m) ideal_[m] = std::min(ideal_[m], p.F[m]);
}

bool MOEAD::step() {
    const int N = static_cast<int>(pop_.size());
    const std::vector<int> order = rng_.permutation(N);
    std::vector<int> buf;
    for (int k : order) {
        // NeighborhoodSelection
        int pa, pb;
        if (rng_.random() < cfg_.moead_prob_neighbor_mating) {
            rng_.permutation(neighbors_[k].size(), buf);
            pa = neighbors_[k][buf[0]];
            pb = neighbors_[k][buf[1]];
        } else {
            rng_.permutation(N, buf);
            pa = buf[0];
            pb = buf[1];
        }
        // mating with n_offsprings = 1, n_max_iterations = 1, no duplicate elimination
        std::vector<Perm> cand = crossover({{&pop_[pa].X, &pop_[pb].X}});
        mutate(cand);
        for (auto& x : cand) problem_.repair(x);
        GAIndividual off;
        off.X = std::move(cand[0]);  // only the first offspring is kept; choice() over 1 item draws nothing
        off.F = problem_.evaluate(off.X);
        ++n_eval_;
        for (int m = 0; m < 2; ++m) ideal_[m] = std::min(ideal_[m], off.F[m]);
        // _replace with Tchebicheff decomposition
        const auto& Nk = neighbors_[k];
        std::vector<char> better(Nk.size());
        for (size_t j = 0; j < Nk.size(); ++j) {
            const Obj& w = ref_dirs_[Nk[j]];
            const Obj& f = pop_[Nk[j]].F;
            const double fv = std::max(std::fabs(f[0] - ideal_[0]) * w[0], std::fabs(f[1] - ideal_[1]) * w[1]);
            const double ov = std::max(std::fabs(off.F[0] - ideal_[0]) * w[0], std::fabs(off.F[1] - ideal_[1]) * w[1]);
            better[j] = ov < fv;
        }
        for (size_t j = 0; j < Nk.size(); ++j) if (better[j]) pop_[Nk[j]] = off;
    }
    return true;
}
