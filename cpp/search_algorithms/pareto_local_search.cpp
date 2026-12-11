#include "search_algorithms/pareto_local_search.hpp"

#include <algorithm>
#include <cmath>

#include <cinttypes>

ParetoLocalSearch::ParetoLocalSearch(const PermutationProblem& problem, const PLSConfig& cfg)
    : problem_(problem), cfg_(cfg) {
    rng_.seed(static_cast<uint32_t>(cfg.seed));
    n_iter_ = cfg.n_restarts > 0 ? cfg.n_iter / cfg.n_restarts : cfg.n_iter;
    max_time_ = cfg.max_time > 0 ? cfg.max_time : 24.0 * 3600.0;
}

double ParetoLocalSearch::elapsed() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
}

int ParetoLocalSearch::new_ind(Perm x) {
    Ind ind;
    ind.X = std::move(x);
    ind.F = problem_.evaluate(ind.X);
    ++fn_evaluations_;
    ++total_evaluations_;
    arena_.push_back(std::move(ind));
    return static_cast<int>(arena_.size()) - 1;
}

std::vector<int> ParetoLocalSearch::first_front(const std::vector<int>& ids) const {
    const auto fronts = pareto::fast_nds(static_cast<int>(ids.size()), [&](int i) -> const Obj& { return arena_[ids[i]].F; });
    std::vector<int> out;
    for (int i : fronts[0]) out.push_back(ids[i]);
    return out;
}

bool ParetoLocalSearch::contains_X(const std::vector<int>& ids, const Perm& x) const {
    for (int id : ids) if (arena_[id].X == x) return true;
    return false;
}

// objective vectors closer than this (in both objectives) count as equal in the PLS archive
// (F_TOL in search_algorithms/pareto_local_search.py)
static constexpr double kFTol = 1e-9;

bool ParetoLocalSearch::contains_F(const std::vector<int>& ids, const Obj& f) const {
    for (int id : ids) {
        const Obj& g = arena_[id].F;
        if (std::fabs(f[0] - g[0]) <= kFTol && std::fabs(f[1] - g[1]) <= kFTol) return true;
    }
    return false;
}

std::vector<int> ParetoLocalSearch::initialize() {
    std::vector<int> optimal_set;
    for (int i = 0; i < 100; ++i) {
        const int id = new_ind(problem_.sample(rng_));
        arena_[id].V = 0;
        optimal_set.push_back(id);
    }
    return optimal_set;
}

std::vector<int> ParetoLocalSearch::get_neighbors(int s) {
    if (trace_) {
        const Perm& x = arena_[s].X;
        const uint32_t crc = perm_crc(0, x);
        std::fprintf(trace_, "S %ld %08x %016" PRIx64 " %016" PRIx64 "\n", fn_evaluations_, crc,
                     dbits(arena_[s].F[0]), dbits(arena_[s].F[1]));
    }
    const Perm base = arena_[s].X;  // copy: the arena may grow below
    const int n = static_cast<int>(base.size());
    std::vector<int> neighborhood;
    // swap moves (skipped if equal to a solution of visited_solutions); anytime stop: no evaluation
    // past the budget
    for (int i = 1; i < n - 1; ++i)
        for (int j = i + 1; j < n; ++j) {
            if (fn_evaluations_ >= n_iter_) return neighborhood;
            Perm nb = base;
            std::swap(nb[i], nb[j]);
            if (contains_X(visited_solutions_, nb)) continue;
            neighborhood.push_back(new_ind(std::move(nb)));
        }
    // inversion moves
    for (int i = 1; i < n - 1; ++i)
        for (int j = i + 1; j < n; ++j) {
            if (fn_evaluations_ >= n_iter_) return neighborhood;
            Perm nb = base;
            std::reverse(nb.begin() + i, nb.begin() + j + 1);
            neighborhood.push_back(new_ind(std::move(nb)));
        }
    return neighborhood;
}

std::vector<int> ParetoLocalSearch::pls(const std::vector<int>& optimal_set_in) {
    long k = 0;
    visited_solutions_ = optimal_set_in;
    std::vector<int> optimal_prime = optimal_set_in;
    while (true) {
        const int index = static_cast<int>(rng_.randint(optimal_prime.size()));
        const int s = optimal_prime[index];
        const std::vector<int> neighborhood = get_neighbors(s);
        for (int nb : neighborhood) {
            const Obj& fn = arena_[nb].F;
            const Obj& fs = arena_[s].F;
            if (fn[0] <= fs[0] || fn[1] <= fs[1]) {
                arena_[nb].V = 0;
                // one solution per objective vector: other encodings of an archived solution are not added
                if (!contains_X(optimal_prime, arena_[nb].X) && !contains_F(optimal_prime, fn)) optimal_prime.push_back(nb);
                optimal_prime = first_front(optimal_prime);
            }
        }
        arena_[s].V = 1;
        size_t n_unvisited = 0;
        for (int id : optimal_prime) n_unvisited += arena_[id].V == 0;
        if (n_unvisited == 0) break;
        if (fn_evaluations_ > 1000 * k) {
            ++k;
            hv_evals_.push_back(total_evaluations_);
            hv_history_.push_back(pareto::hypervolume(static_cast<int>(optimal_prime.size()),
                                                      [&](int i) -> const Obj& { return arena_[optimal_prime[i]].F; },
                                                      problem_.reference_point()));
        }
        if (fn_evaluations_ >= n_iter_) break;
        if (elapsed() > max_time_) break;
    }
    return optimal_prime;
}

std::vector<int> ParetoLocalSearch::mpls(const std::vector<int>& optimal_set) {
    std::vector<int> A = optimal_set;
    int k = 0;
    while (true) {
        ++k;
        fn_evaluations_ = 0;
        const int s = new_ind(problem_.sample(rng_));
        // deactivate(s, A): s plus every member of A not comparable with s
        std::vector<int> A_prime{s};
        for (int a : A) if (pareto::relation(arena_[s].F, arena_[a].F) == 0) A_prime.push_back(a);
        const std::vector<int> result = pls(A_prime);
        A.insert(A.end(), result.begin(), result.end());
        const auto fronts = pareto::fast_nds(static_cast<int>(A.size()), [&](int i) -> const Obj& { return arena_[A[i]].F; });
        const auto kept = pareto::dedup_front(fronts[0], [&](int i) -> const Obj& { return arena_[A[i]].F; });
        std::vector<int> next;
        for (int i : kept) next.push_back(A[i]);
        A.swap(next);
        if (k >= cfg_.n_restarts) break;
        if (elapsed() > max_time_) break;
    }
    return A;
}

std::vector<int> ParetoLocalSearch::main_loop() {
    start_ = std::chrono::steady_clock::now();
    const std::vector<int> init = initialize();
    const std::vector<int> archive = cfg_.n_restarts > 0 ? mpls(init) : pls(init);
    return first_front(archive);
}
