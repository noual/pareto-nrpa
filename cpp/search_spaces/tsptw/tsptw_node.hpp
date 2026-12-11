// MO-TSPTW as a Pareto-NRPA search space: port of search_spaces/tsptw/tsptw_node.py::TSPTWState
// plus the tsptw_moo branches of ParetoNRPA (_code, bias, zobrist table) and MCTSAgent.
// TSPTWNodeSpace satisfies the search-space requirements listed in
// search_algorithms/pareto_nrpa/pareto_nrpa.hpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

#include "common/fingerprint.hpp"
#include "common/types.hpp"
#include "search_spaces/tsptw/tsptw_instance.hpp"

class TSPTWState {
public:
    explicit TSPTWState(const TSPTWInstance* inst) : I_(inst) {
        path.reserve(inst->n + 1);
        visit_times.reserve(inst->n + 1);
        visited.assign(inst->n, 0);
        reset();
    }

    void reset() {
        path.assign(1, 0);
        current_time = 0.0;
        std::fill(visited.begin(), visited.end(), 0);
        visited[0] = 1;
        n_unvisited = I_->n - 1;
        visit_times.assign(1, {0, 0.0});
    }

    bool is_complete() const {
        return path.size() >= 2 && path.front() == 0 && path.back() == 0 && n_unvisited == 0;
    }

    // TSPTWState.get_action_tuples(), same three-stage filter and ordering.
    void legal_moves(std::vector<int>& out) const {
        out.clear();
        const int n = I_->n;
        const int cur = path.back();
        if (n_unvisited == 0 && cur != 0) { out.push_back(0); return; }
        const double ct = current_time;
        // 1) cities that will be late whatever we do: they are forced
        for (int i = 1; i < n; ++i)
            if (!visited[i] && (ct + I_->service[cur]) + I_->tm(cur, i) > I_->tw_close[i]) out.push_back(i);
        if (!out.empty()) return;
        // 2) cities whose visit does not make another unvisited city late.
        // Python tests, for each unvisited i, whether some unvisited j != i satisfies
        //   ct <= l_j  and  ct + tm[cur][j] + s_cur <= l_j  and  arrive_i > l_j.
        // The first two conditions do not depend on i, so "some j exists" is equivalent to
        // arrive_i > min{l_j : j candidate, j != i}. Keeping the smallest and second
        // smallest l_j gives the same booleans in O(n) instead of O(n^2).
        const double inf = std::numeric_limits<double>::infinity();
        double min1 = inf, min2 = inf;
        int arg1 = -1;
        for (int j = 1; j < n; ++j) {
            if (visited[j]) continue;
            const double lj = static_cast<double>(I_->tw_close[j]);
            if (ct <= lj && (ct + I_->tm(cur, j)) + I_->service[cur] <= lj) {
                if (lj < min1) { min2 = min1; min1 = lj; arg1 = j; }
                else if (lj < min2) { min2 = lj; }
            }
        }
        for (int i = 1; i < n; ++i) {
            if (visited[i]) continue;
            const double arrive_i = std::max((ct + I_->tm(cur, i)) + I_->service[i], static_cast<double>(I_->tw_open[i]));
            const bool trop_tard = arrive_i > (i == arg1 ? min2 : min1);
            if (!trop_tard) out.push_back(i);
        }
        if (!out.empty()) return;
        // 3) fallback: every unvisited city
        for (int i = 1; i < n; ++i)
            if (!visited[i]) out.push_back(i);
    }

    void play(int j) {
        const int cur = path.back();
        const double e = static_cast<double>(I_->tw_open[j]);
        double arrival = (current_time + I_->service[cur]) + I_->tm(cur, j);
        const double wait = e - arrival;  // max(0, e_i - arrival_time_j)
        if (wait > 0) arrival += wait;
        if (j != 0 && !visited[j]) { visited[j] = 1; --n_unvisited; }
        visit_times.push_back({j, arrival});
        path.push_back(j);
        current_time = arrival;
    }

    // ParetoNRPA._code(node, move) for tsptw_moo: index of the (current city, move) pair
    size_t code(int move) const { return static_cast<size_t>(path.back()) * I_->n + move; }

    // ParetoNRPA._playout reward for tsptw_moo (both objectives minimised):
    // (-(score - 1e6*nv), -(secondary - 1e6*nv)), score = -sum(travel), secondary = -sum(cost)
    Obj objectives() const {
        double score = 0.0, secondary = 0.0;
        for (size_t k = 0; k + 1 < path.size(); ++k) score -= I_->tm(path[k], path[k + 1]);
        long nv = 0;
        for (const auto& vt : visit_times)
            if (vt.second > static_cast<double>(I_->tw_close[vt.first])) ++nv;
        for (size_t k = 0; k + 1 < path.size(); ++k) secondary -= I_->cm(path[k], path[k + 1]);
        const double pen = 1e6 * static_cast<double>(nv);
        return {-(score - pen), -(secondary - pen)};
    }

    std::vector<int> path;
    double current_time = 0.0;
    std::vector<char> visited;
    int n_unvisited = 0;
    std::vector<std::pair<int, double>> visit_times;

private:
    const TSPTWInstance* I_;
};

struct TSPTWNodeSpace {
    using State = TSPTWState;
    // a code (from, to) is read/written at most once along a sequence: the policy can be
    // updated in place during adapt (see pareto_nrpa.hpp)
    static constexpr bool codes_may_repeat = false;

    explicit TSPTWNodeSpace(const TSPTWInstance& inst) : I(inst) {}

    State new_state() const { return State(&I); }
    // Policies are dense vectors indexed by code (from_city * n + to_city)
    size_t n_codes() const { return static_cast<size_t>(I.n) * I.n; }
    // GNRPA bias b[code]
    double bias(size_t code) const { return I.bias[code]; }
    // b[(from, to)] (Pareto-MCTS playout bias)
    double move_bias(int from, int to) const { return I.b(from, to); }
    // moves are integers in [0, n_moves())
    int n_moves() const { return I.n; }
    // Number of random.randint draws made by adapt_search_space (initialize_zobrist_table)
    int n_zobrist_draws() const { return I.n; }
    // Upper bound on the length of a playout (used to reserve memory only)
    size_t max_moves() const { return static_cast<size_t>(I.n); }
    const double* reference_point() const { return I.nadir; }

    // --dump-instance (compared with verify/py_reference.py --dump-instance)
    void dump(std::FILE* f) const {
        std::fprintf(f, "n %d\nnadir %016llx %016llx\n", I.n, (unsigned long long)dbits(I.nadir[0]),
                     (unsigned long long)dbits(I.nadir[1]));
        for (int i = 0; i < I.n; ++i) std::fprintf(f, "tw %d %ld %ld\n", i, I.tw_open[i], I.tw_close[i]);
        for (int i = 0; i < I.n; ++i)
            for (int j = 0; j < I.n; ++j)
                std::fprintf(f, "m %d %d %016llx %016llx %016llx\n", i, j, (unsigned long long)dbits(I.tm(i, j)),
                             (unsigned long long)dbits(I.cm(i, j)), (unsigned long long)dbits(I.b(i, j)));
    }

    const TSPTWInstance& I;
};
