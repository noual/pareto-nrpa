// Port of search_algorithms/pareto_nrpa/pareto_nrpa.py (classes PolicyManager and ParetoNRPA).
//
// ParetoNRPA<Space> is a template so that the search-space calls in the playout loop are
// inlined. Space must provide (see search_spaces/tsptw/tsptw_node.hpp for an example):
//
//   using State = ...;                 the node (TSPTWState for tsptw_moo), with
//       void   reset();                    back to the root
//       bool   is_complete() const;        terminal node
//       void   legal_moves(std::vector<int>& out) const;   get_action_tuples(), same order
//       size_t code(int move) const;       ParetoNRPA._code(node, move), in [0, n_codes())
//       void   play(int move);
//       Obj    objectives() const;         reward of a terminal node (both minimised)
//   static constexpr bool codes_may_repeat;   true if a code can be met again later in the same
//                                     sequence (then adapt keeps the pre-update values aside)
//   State  new_state() const;
//   size_t n_codes() const;            policy size (policies are dense vectors indexed by code)
//   double bias(size_t code) const;    GNRPA bias added to the policy values in the softmax
//   int    n_zobrist_draws() const;    random.randint(0, 2**32) draws made by adapt_search_space
//   size_t max_moves() const;          upper bound on a playout length (memory reservation only)
//   const double* reference_point() const;   hypervolume reference point
#pragma once

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "common/fingerprint.hpp"
#include "common/numpy_compat.hpp"
#include "common/pareto.hpp"
#include "common/rng.hpp"
#include "common/types.hpp"

struct Individual {
    std::vector<int> X;  // sequence of moves played
    Obj F;               // objectives (minimised)
    int P;               // index of the policy that generated it
};
using Population = std::vector<Individual>;

struct ParetoNRPAConfig {
    int level = 4;
    double alpha = 0.5;          // nrpa_alpha
    double softmax_temp = 1.0;
    long n_iter = 100000;        // total budget; per-level iterations = ceil(n_iter ** (1/level))
    int n_policies = 4;
    double max_time = 0.0;       // seconds; <= 0 means "no time limit" (24h, as in Python)
    uint64_t seed = 0;           // seeds random.seed(seed) and np.random.seed(seed)
};

// A policy is the Python dict {code: weight}, stored densely; missing keys are 0,
// exactly like policy.get(code, 0).
using Policy = std::vector<double>;

struct PolicyManager {
    std::vector<Policy> policies;
    std::vector<double> weights;
    double alpha = 0.5;
};

template <class Space>
class ParetoNRPA {
public:
    ParetoNRPA(const Space& space, const ParetoNRPAConfig& cfg);

    // main_loop(): returns the first non-dominated front of the final optimal set
    Population main_loop();

    int n_iter() const { return n_iter_; }
    long advancement() const { return advancement_; }
    const std::vector<double>& hypervolume_history() const { return hv_history_; }
    const PolicyManager& policy_manager() const { return pm_; }

    // Optional: one line per playout ("E <adv> <policy> <F0 bits> <F1 bits> <moves...>")
    void set_trace(std::FILE* f) { trace_ = f; }

private:
    Population nrpa(int level, PolicyManager& pm);
    Individual playout(const Policy& policy);
    void adapt(PolicyManager& pm, const Population& optimal_set);
    void record_anytime(const Individual& ind);

    const Space& space_;
    ParetoNRPAConfig cfg_;
    int n_iter_;
    double max_time_;
    PyRandom py_rng_;
    NumpyLegacyRandom np_rng_;
    PolicyManager pm_;
    long advancement_ = 0;
    std::vector<double> hv_history_;
    std::vector<Obj> anytime_F_;  // anytime_pareto_set (only F is ever read)
    std::chrono::steady_clock::time_point start_;
    std::FILE* trace_ = nullptr;

    // adapt() for codes_may_repeat: policy values at the start of the current sequence
    // (saved_[c] is valid when stamp_[c] == epoch_)
    std::vector<double> saved_;
    std::vector<uint64_t> stamp_;
    uint64_t epoch_ = 0;

    // scratch buffers (avoid allocations in the hot loops)
    typename Space::State state_;
    std::vector<int> moves_;
    std::vector<double> vals_, cum_;
};

// ----------------------------------------------------------------------------- implementation

template <class Space>
ParetoNRPA<Space>::ParetoNRPA(const Space& space, const ParetoNRPAConfig& cfg)
    : space_(space), cfg_(cfg), state_(space.new_state()) {
    // __init__: iteration budget per level
    double n_iter = static_cast<double>(cfg.n_iter);
    if (cfg.max_time > 0) {
        max_time_ = cfg.max_time;
        n_iter = std::ceil(std::pow(120.0 * max_time_, 1.0 / cfg.level));
    } else {
        max_time_ = 24.0 * 3600.0;
    }
    n_iter_ = static_cast<int>(std::ceil(std::pow(n_iter, 1.0 / cfg.level)));

    // random.seed(seed); np.random.seed(seed)  (done by the caller in Python)
    py_rng_.seed(cfg.seed);
    np_rng_.seed(static_cast<uint32_t>(cfg.seed));

    // adapt_search_space: initialize_zobrist_table() draws random.randint(0, 2**32).
    // The table itself is unused when moves are coded directly (tsptw_moo), but the draws
    // advance Python's RNG, so we replay them.
    for (int i = 0; i < space_.n_zobrist_draws(); ++i) py_rng_.randint(0, 1ULL << 32);

    // _initialize()
    pm_.alpha = cfg.alpha;
    pm_.policies.assign(cfg.n_policies, Policy(space_.n_codes(), 0.0));
    pm_.weights.assign(cfg.n_policies, 1.0);
}

template <class Space>
Individual ParetoNRPA<Space>::playout(const Policy& policy) {
    auto& s = state_;
    s.reset();
    Individual ind;
    ind.X.reserve(space_.max_moves());
    while (!s.is_complete()) {
        s.legal_moves(moves_);
        const size_t k = moves_.size();
        vals_.resize(k);
        // softmax_temp_fn(policy_values, tau, b): exp(x / tau + b) / sum
        for (size_t a = 0; a < k; ++a) {
            const size_t code = s.code(moves_[a]);
            vals_[a] = npc::exp(policy[code] / cfg_.softmax_temp + space_.bias(code));
        }
        const double z = npc::sum(vals_.data(), static_cast<std::ptrdiff_t>(k));
        for (size_t a = 0; a < k; ++a) vals_[a] = vals_[a] / z;
        const size_t idx = py_rng_.choices_index(vals_.data(), k, cum_);
        const int action = moves_[idx];
        ind.X.push_back(action);
        s.play(action);
    }
    ind.F = s.objectives();
    return ind;
}

template <class Space>
void ParetoNRPA<Space>::adapt(PolicyManager& pm, const Population& optimal_set) {
    const int m = static_cast<int>(optimal_set.size());
    // distances = RankAndCrowding().do(...); dist = where(crowding == inf, 2, crowding)
    std::vector<double> dist = pareto::rank_and_crowding(m, [&](int i) -> const Obj& { return optimal_set[i].F; });
    for (double& d : dist)
        if (d == std::numeric_limits<double>::infinity()) d = 2.0;

    auto& s = state_;
    // zip(optimal_set, dist): element k is paired with the k-th survivor's crowding
    for (int e = 0; e < m; ++e) {
        const Individual& elem = optimal_set[e];
        const double dis = dist[e];
        // Python builds pol_prime = policy.copy(), reads the probabilities from `policy` (the
        // values before this sequence) and accumulates the updates in pol_prime.
        Policy& pol = pm.policies[elem.P];
        s.reset();
        if constexpr (!Space::codes_may_repeat) {
            // Every code is met at most once along the sequence (tsptw_moo, motsp: row = current
            // city, never revisited), so reading it before writing it, in place, gives the same
            // arithmetic without the copy.
            for (int action : elem.X) {
                s.legal_moves(moves_);
                const size_t k = moves_.size();
                vals_.resize(k);
                double z = 0.0;
                for (size_t a = 0; a < k; ++a) {
                    const size_t code = s.code(moves_[a]);
                    vals_[a] = npc::exp(pol[code] + space_.bias(code));  // old value: not written yet
                    z += vals_[a];
                }
                const size_t best = s.code(action);
                pol[best] = pol[best] + pm.alpha * dis;
                for (size_t a = 0; a < k; ++a) {
                    const size_t code = s.code(moves_[a]);
                    pol[code] = pol[code] - (pm.alpha * dis) * (vals_[a] / z);
                }
                s.play(action);
            }
        } else {
            // Codes can come back (mocvrp: the depot row): updates are written in place, and
            // the value a code had before the sequence is saved the first time it is written.
            if (stamp_.empty()) { stamp_.assign(space_.n_codes(), 0); saved_.assign(space_.n_codes(), 0.0); }
            ++epoch_;
            auto before = [&](size_t code) { return stamp_[code] == epoch_ ? saved_[code] : pol[code]; };
            auto write = [&](size_t code, double v) {
                if (stamp_[code] != epoch_) { saved_[code] = pol[code]; stamp_[code] = epoch_; }
                pol[code] = v;
            };
            for (int action : elem.X) {
                const size_t best = s.code(action);
                write(best, pol[best] + pm.alpha * dis);
                s.legal_moves(moves_);
                const size_t k = moves_.size();
                vals_.resize(k);
                double z = 0.0;
                for (size_t a = 0; a < k; ++a) {
                    const size_t code = s.code(moves_[a]);
                    vals_[a] = npc::exp(before(code) + space_.bias(code));
                    z += vals_[a];
                }
                for (size_t a = 0; a < k; ++a) {
                    const size_t code = s.code(moves_[a]);
                    write(code, pol[code] - (pm.alpha * dis) * (vals_[a] / z));
                }
                s.play(action);
            }
        }
    }

    // update_weights(): 1 / (1 + number of points of the policy in the optimal set)
    std::vector<int> counts(pm.policies.size(), 1);
    for (const auto& ind : optimal_set) ++counts[ind.P];
    for (size_t p = 0; p < counts.size(); ++p) pm.weights[p] = 1.0 / counts[p];
}

template <class Space>
void ParetoNRPA<Space>::record_anytime(const Individual& ind) {
    anytime_F_.push_back(ind.F);
    if (advancement_ % 1000 != 0) return;
    auto get = [&](int i) -> const Obj& { return anytime_F_[i]; };
    const auto fronts = pareto::fast_nds(static_cast<int>(anytime_F_.size()), get);
    const auto kept = pareto::dedup_front(fronts[0], get);
    std::vector<Obj> next;
    next.reserve(kept.size());
    for (int i : kept) next.push_back(anytime_F_[i]);
    anytime_F_.swap(next);
    hv_history_.push_back(pareto::hypervolume(static_cast<int>(anytime_F_.size()), get, space_.reference_point()));
}

template <class Space>
Population ParetoNRPA<Space>::nrpa(int level, PolicyManager& pm) {
    if (level == 0) {
        const int p = static_cast<int>(np_rng_.choice_index(pm_.policies.size()));
        Individual ind = playout(pm.policies[p]);
        ind.P = p;
        ++advancement_;
        if (trace_) {
            std::fprintf(trace_, "E %ld %d %016" PRIx64 " %016" PRIx64, advancement_, p, dbits(ind.F[0]), dbits(ind.F[1]));
            for (int c : ind.X) std::fprintf(trace_, " %d", c);
            std::fputc('\n', trace_);
        }
        record_anytime(ind);
        return Population{std::move(ind)};
    }

    Population optimal_set;
    for (int it = 0; it < n_iter_; ++it) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        if (elapsed > max_time_) return optimal_set;
        Population result;
        if (level == 1) {
            result = nrpa(0, pm);
        } else {
            PolicyManager pm_copy = pm;
            result = nrpa(level - 1, pm_copy);
        }
        for (auto& r : result) optimal_set.push_back(std::move(r));

        auto get = [&](int i) -> const Obj& { return optimal_set[i].F; };
        const auto fronts = pareto::fast_nds(static_cast<int>(optimal_set.size()), get);
        std::vector<int> indexes = pareto::dedup_front(fronts[0], get);

        // make sure every policy keeps at least one point (taken from the next fronts)
        const size_t n_first = indexes.size();
        for (int p = 0; p < static_cast<int>(pm.policies.size()); ++p) {
            bool present = false;
            for (size_t k = 0; k < n_first; ++k)
                if (optimal_set[indexes[k]].P == p) { present = true; break; }
            if (present) continue;
            bool finished = false;
            for (size_t j = 1; j < fronts.size() && !finished; ++j)
                for (int f : fronts[j])
                    if (optimal_set[f].P == p) { indexes.push_back(f); finished = true; break; }
        }

        Population next;
        next.reserve(indexes.size());
        for (int i : indexes) next.push_back(optimal_set[i]);
        optimal_set.swap(next);

        adapt(pm, optimal_set);
    }
    return optimal_set;
}

template <class Space>
Population ParetoNRPA<Space>::main_loop() {
    start_ = std::chrono::steady_clock::now();
    Population optimal_set = nrpa(cfg_.level, pm_);
    // result(): first non-dominated front (no duplicate filtering)
    auto get = [&](int i) -> const Obj& { return optimal_set[i].F; };
    Population out;
    if (optimal_set.empty()) return out;
    const auto fronts = pareto::fast_nds(static_cast<int>(optimal_set.size()), get);
    for (int i : fronts.front()) out.push_back(optimal_set[i]);
    return out;
}
