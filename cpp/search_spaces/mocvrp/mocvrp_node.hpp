// MOCVRP as a Pareto-NRPA search space: port of search_spaces/mocvrp/mocvrp_node.py::MOCVRPState
// and the "mocvrp" branches of ParetoNRPA / MCTSAgent. A move is a customer that still fits in
// the current vehicle, or the depot (0) to end the current route. MOCVRPNodeSpace satisfies the
// search-space requirements listed in search_algorithms/pareto_nrpa/pareto_nrpa.hpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "common/fingerprint.hpp"
#include "common/types.hpp"
#include "search_spaces/mocvrp/mocvrp_instance.hpp"

class MOCVRPState {
public:
    explicit MOCVRPState(const MOCVRPInstance* inst) : I_(inst) {
        path.reserve(2 * inst->n_nodes + 1);
        visited.assign(inst->n_nodes, 0);
        reset();
    }

    void reset() {
        path.assign(1, 0);
        std::fill(visited.begin(), visited.end(), 0);
        visited[0] = 1;
        n_unvisited = I_->n;
        load = 0;
    }

    bool is_complete() const { return path.size() >= 2 && path.back() == 0 && n_unvisited == 0; }

    // get_action_tuples(): depot first (unless already there), then the unvisited customers
    // that fit in the vehicle, in increasing order
    void legal_moves(std::vector<int>& out) const {
        out.clear();
        const int cur = path.back();
        if (cur != 0) out.push_back(0);
        if (n_unvisited == 0) return;
        for (int c = 1; c < I_->n_nodes; ++c)
            if (!visited[c] && load + I_->demand[c] <= I_->capacity) out.push_back(c);
    }

    // ParetoNRPA._code: current node * n_nodes + next node
    size_t code(int move) const { return static_cast<size_t>(path.back()) * I_->n_nodes + move; }

    void play(int node) {
        path.push_back(node);
        if (node == 0) {
            load = 0;
        } else {
            load += I_->demand[node];
            if (!visited[node]) { visited[node] = 1; --n_unvisited; }
        }
    }

    Obj objectives() const { return I_->objectives(path, path.size()); }

    std::vector<int> path;
    std::vector<char> visited;
    int n_unvisited = 0;
    int load = 0;

private:
    const MOCVRPInstance* I_;
};

struct MOCVRPNodeSpace {
    using State = MOCVRPState;
    // the depot is visited several times, so the codes (0, j) are read again later in the same
    // sequence: adapt must read the policy as it was before the sequence (see pareto_nrpa.hpp)
    static constexpr bool codes_may_repeat = true;

    explicit MOCVRPNodeSpace(const MOCVRPInstance& inst) : I(inst) {}

    State new_state() const { return State(&I); }
    size_t n_codes() const { return static_cast<size_t>(I.n_nodes) * I.n_nodes; }
    double bias(size_t code) const { return I.bias[code]; }
    // b[(from, to)] (Pareto-MCTS playout bias)
    double move_bias(int from, int to) const { return I.b(from, to); }
    // moves are integers in [0, n_moves())
    int n_moves() const { return I.n_nodes; }
    int n_zobrist_draws() const { return I.n_nodes; }
    size_t max_moves() const { return static_cast<size_t>(2 * I.n_nodes); }
    const double* reference_point() const { return I.nadir; }

    // --dump-instance (compared with verify/py_reference.py --dump-instance)
    void dump(std::FILE* f) const {
        std::fprintf(f, "n %d\nnadir %016llx %016llx\ncapacity %d\n", I.n_nodes, (unsigned long long)dbits(I.nadir[0]),
                     (unsigned long long)dbits(I.nadir[1]), I.capacity);
        for (int i = 0; i < I.n_nodes; ++i) std::fprintf(f, "demand %d %d\n", i, I.demand[i]);
        for (int i = 0; i < I.n_nodes; ++i)
            for (int j = 0; j < I.n_nodes; ++j)
                std::fprintf(f, "m %d %d %016llx %016llx\n", i, j, (unsigned long long)dbits(I.d(i, j)),
                             (unsigned long long)dbits(I.b(i, j)));
    }

    const MOCVRPInstance& I;
};
