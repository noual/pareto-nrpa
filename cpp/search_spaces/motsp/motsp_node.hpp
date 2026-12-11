// MOTSP as a Pareto-NRPA search space: port of search_spaces/motsp/motsp_node.py::MOTSPState
// and the "motsp" branches of ParetoNRPA / MCTSAgent. MOTSPNodeSpace satisfies the
// search-space requirements listed in search_algorithms/pareto_nrpa/pareto_nrpa.hpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "common/fingerprint.hpp"
#include "common/types.hpp"
#include "search_spaces/motsp/motsp_instance.hpp"

class MOTSPState {
public:
    explicit MOTSPState(const MOTSPInstance* inst) : I_(inst) {
        path.reserve(inst->n + 1);
        visited.assign(inst->n, 0);
        reset();
    }

    void reset() {
        path.assign(1, 0);
        std::fill(visited.begin(), visited.end(), 0);
        visited[0] = 1;
        n_unvisited = I_->n - 1;
    }

    bool is_complete() const { return path.size() >= 2 && path.back() == 0 && n_unvisited == 0; }

    // get_action_tuples(): unvisited cities in increasing order, then city 0 to close the tour
    void legal_moves(std::vector<int>& out) const {
        out.clear();
        if (n_unvisited == 0) {
            if (path.back() != 0) out.push_back(0);
            return;
        }
        for (int v = 1; v < I_->n; ++v)
            if (!visited[v]) out.push_back(v);
    }

    // ParetoNRPA._code: current city * n + next city
    size_t code(int move) const { return static_cast<size_t>(path.back()) * I_->n + move; }

    void play(int city) {
        path.push_back(city);
        if (city != 0 && !visited[city]) { visited[city] = 1; --n_unvisited; }
    }

    Obj objectives() const { return I_->objectives(path, path.size()); }

    std::vector<int> path;
    std::vector<char> visited;
    int n_unvisited = 0;

private:
    const MOTSPInstance* I_;
};

struct MOTSPNodeSpace {
    using State = MOTSPState;
    // a code (from, to) is read/written at most once along a sequence: the policy can be
    // updated in place during adapt (see pareto_nrpa.hpp)
    static constexpr bool codes_may_repeat = false;

    explicit MOTSPNodeSpace(const MOTSPInstance& inst) : I(inst) {}

    State new_state() const { return State(&I); }
    size_t n_codes() const { return static_cast<size_t>(I.n) * I.n; }
    double bias(size_t code) const { return I.bias[code]; }
    // b[(from, to)] (Pareto-MCTS playout bias)
    double move_bias(int from, int to) const { return I.b(from, to); }
    // moves are integers in [0, n_moves())
    int n_moves() const { return I.n; }
    int n_zobrist_draws() const { return I.n; }
    size_t max_moves() const { return static_cast<size_t>(I.n); }
    const double* reference_point() const { return I.nadir; }

    // --dump-instance (compared with verify/py_reference.py --dump-instance)
    void dump(std::FILE* f) const {
        std::fprintf(f, "n %d\nnadir %016llx %016llx\n", I.n, (unsigned long long)dbits(I.nadir[0]),
                     (unsigned long long)dbits(I.nadir[1]));
        for (int i = 0; i < I.n; ++i)
            for (int j = 0; j < I.n; ++j)
                std::fprintf(f, "m %d %d %016llx %016llx %016llx\n", i, j, (unsigned long long)dbits(I.dist1(i, j)),
                             (unsigned long long)dbits(I.dist2(i, j)), (unsigned long long)dbits(I.b(i, j)));
    }

    const MOTSPInstance& I;
};
