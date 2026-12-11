// Port of search_algorithms/pareto_mcts.py (class Pareto_UCT): Pareto-MCTS with
//   selection  : non-dominated sorting of the children's lower-confidence vectors
//                mean(clip(results, 0, 1000)) - C' * sqrt(4 log(N_parent + log 2) / n_child),
//                C' = max(C, 2 * (max - min of the children's scalar mean result)),
//                unvisited children score (-inf, -inf); uniform pick in the first front;
//   expansion  : all children at once, uniform pick of one;
//   playout    : softmax(1 + b[current city, a]) over the legal moves a (np.random.choice);
//   backprop   : the result vector is appended to every node up to the root;
//   anytime set: every playout is archived; every 1000 playouts the archive is reduced to its
//                (de-duplicated) first front and its hypervolume recorded.
//
// ParetoMCTS<Space> is a template over the search space. Space must provide:
//   using State = ...;   with reset(), is_complete(), legal_moves(out), play(move), objectives()
//   State  new_state() const;
//   double move_bias(int from, int to) const;   GNRPA bias b[(from, to)]
//   int    n_moves() const;                     moves are integers in [0, n_moves())
//   size_t max_moves() const;                   memory reservation only
//   const double* reference_point() const;
//
// Exactness. Every np.random draw is reproduced in order. The numpy reductions are emulated:
// np.mean(axis=0) of an (m, 2) array adds the rows in order (kept as a running sum); the
// flattened np.mean adds the pairwise sums of consecutive 8192-value chunks in order, so each
// node keeps the running total of its completed chunks and only the last chunk is re-summed.
// np.log / np.exp are taken from the C library; see README.
#pragma once

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common/fingerprint.hpp"
#include "common/numpy_compat.hpp"
#include "common/pareto.hpp"
#include "common/rng.hpp"
#include "common/types.hpp"

struct ParetoMCTSConfig {
    long n_iter = 10000;              // search.n_iter: selection/expansion iterations
    double C = 1.0;                   // search.C
    int playouts_per_selection = 10;  // search.playouts_per_selection
    double max_time = 0.0;            // seconds; <= 0 means "no time limit" (24h, as in Python)
    uint64_t seed = 0;                // np.random.seed(seed)
};

struct MCTSSolution {
    std::vector<int> path;  // state.path of the playout (starts with the root city/depot)
    Obj F;
};

template <class Space>
class ParetoMCTS {
public:
    ParetoMCTS(const Space& space, const ParetoMCTSConfig& cfg);

    // main_loop(): returns the first non-dominated front of the final archive
    std::vector<MCTSSolution> main_loop();

    long advancement() const { return advancement_; }
    size_t tree_size() const { return nodes_.size(); }
    const std::vector<double>& hypervolume_history() const { return hv_history_; }
    // number of playouts when each hypervolume was recorded
    const std::vector<long>& hypervolume_evaluations() const { return hv_evals_; }

    // Optional: one line per playout ("E <adv> <F0 bits> <F1 bits> <path...>")
    void set_trace(std::FILE* f) { trace_ = f; }

private:
    struct Node {
        int parent = -1;
        int move = -1;            // move that leads to this node (-1 for the root)
        int first_child = -1;     // children are created together: [first_child, first_child + n_children)
        int n_children = 0;
        size_t n_vals = 0;        // 2 * len(results)
        double colsum[2] = {0.0, 0.0};      // column sums of clip(results, 0, 1000)
        double chunks_sum = 0.0;  // 0.0 + pairwise(chunk 1) + ... over the completed 8192-value chunks
        std::vector<double> tail; // clip(results) values of the current, incomplete chunk (row-major)
        double flat_mean = 0.0;   // cached np.mean(clip(results)) ...
        size_t flat_n = 0;        // ... valid when computed with flat_n values
        size_t count() const { return n_vals / 2; }
    };

    int selection(int node);
    int expansion(int node);
    Obj playout(int node);
    void backpropagation(int node, const Obj& r);
    void replay(int node);                 // state_ <- state of `node`
    double flat_mean(Node& nd);
    void prune_archive_and_record_hv();
    double elapsed() const;

    const Space& space_;
    ParetoMCTSConfig cfg_;
    double max_time_;
    NumpyLegacyRandom rng_;
    std::vector<Node> nodes_;
    std::vector<MCTSSolution> archive_;    // self.optimal_set
    long advancement_ = 0;
    std::vector<double> hv_history_;
    std::vector<long> hv_evals_;
    std::chrono::steady_clock::time_point start_;
    std::FILE* trace_ = nullptr;

    typename Space::State state_;
    std::vector<int> moves_, seq_, front_buf_, order_buf_;
    std::vector<double> vals_, cdf_, means_;
    // exp(1 + b[from, to]) for the current city `from` of the playout; rows are filled on first use
    std::vector<std::vector<double>> exp_rows_;
    std::vector<Obj> scores_;
};

// ----------------------------------------------------------------------------- implementation

template <class Space>
ParetoMCTS<Space>::ParetoMCTS(const Space& space, const ParetoMCTSConfig& cfg)
    : space_(space), cfg_(cfg), state_(space.new_state()) {
    max_time_ = cfg.max_time > 0 ? cfg.max_time : 24.0 * 3600.0;
    rng_.seed(static_cast<uint32_t>(cfg.seed));
    nodes_.emplace_back();  // root
}

template <class Space>
double ParetoMCTS<Space>::elapsed() const {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
}

template <class Space>
void ParetoMCTS<Space>::replay(int node) {
    seq_.clear();
    for (int v = node; nodes_[v].parent >= 0; v = nodes_[v].parent) seq_.push_back(nodes_[v].move);
    state_.reset();
    for (auto it = seq_.rbegin(); it != seq_.rend(); ++it) state_.play(*it);
}

template <class Space>
double ParetoMCTS<Space>::flat_mean(Node& nd) {
    const size_t n = nd.n_vals;
    if (n == 0) return 0.0;  // np.nan_to_num(np.mean([])) = 0
    if (nd.flat_n != n) {
        const double s = nd.tail.empty()
            ? nd.chunks_sum
            : nd.chunks_sum + npc::pairwise_sum(nd.tail.data(), static_cast<std::ptrdiff_t>(nd.tail.size()));
        nd.flat_mean = s / static_cast<double>(n);
        nd.flat_n = n;
    }
    return nd.flat_mean;
}

template <class Space>
int ParetoMCTS<Space>::selection(int node) {
    static const double LN2 = std::log(2.0);
    const double inf = std::numeric_limits<double>::infinity();
    while (nodes_[node].n_children > 0) {
        const int first = nodes_[node].first_child, k = nodes_[node].n_children;
        // A single child is always selected, and np.random.randint(0, 1) draws nothing.
        if (k == 1) { node = first; continue; }
        // C = max([self.C, 2 * (max - min of the children's mean clipped result)])
        means_.resize(k);
        for (int c = 0; c < k; ++c) means_[c] = flat_mean(nodes_[first + c]);
        const double c_dif = *std::max_element(means_.begin(), means_.end()) -
                             *std::min_element(means_.begin(), means_.end());
        const double C = (2 * c_dif > cfg_.C) ? 2 * c_dif : cfg_.C;
        // _score_node for every child
        const double n_parent = static_cast<double>(nodes_[node].count());
        const double four_log = 4 * std::log(n_parent + LN2);
        scores_.resize(k);
        for (int c = 0; c < k; ++c) {
            const Node& ch = nodes_[first + c];
            const size_t m = ch.count();
            if (m == 0) { scores_[c] = {-inf, -inf}; continue; }
            const double t = C * std::sqrt(four_log / static_cast<double>(m));
            const double md = static_cast<double>(m);
            scores_[c] = {ch.colsum[0] / md - t, ch.colsum[1] / md - t};
        }
        // NonDominatedSorting().do(F)[0], same order
        pareto::first_front(k, [&](int i) -> const Obj& { return scores_[i]; }, front_buf_, order_buf_);
        node = first + front_buf_[rng_.choice_index(front_buf_.size())];
    }
    return node;
}

template <class Space>
int ParetoMCTS<Space>::expansion(int node) {
    replay(node);
    if (state_.is_complete()) return node;
    if (nodes_[node].count() == 0 && nodes_[node].parent >= 0) return node;
    state_.legal_moves(moves_);
    const int first = static_cast<int>(nodes_.size());
    for (int m : moves_) {
        Node ch;
        ch.parent = node;
        ch.move = m;
        nodes_.push_back(std::move(ch));
    }
    nodes_[node].first_child = first;
    nodes_[node].n_children = static_cast<int>(moves_.size());
    return first + static_cast<int>(rng_.choice_index(moves_.size()));
}

template <class Space>
Obj ParetoMCTS<Space>::playout(int node) {
    int from = nodes_[node].move;  // sequence[-1][0], then the last city played
    if (from < 0) throw std::runtime_error("Pareto-MCTS: playout from the root");
    replay(node);
    if (exp_rows_.empty()) exp_rows_.resize(space_.n_moves());
    while (!state_.is_complete()) {
        std::vector<double>& w = exp_rows_[from];
        if (w.empty()) {
            w.resize(space_.n_moves());
            for (int to = 0; to < space_.n_moves(); ++to) w[to] = npc::exp(1.0 + space_.move_bias(from, to));
        }
        state_.legal_moves(moves_);
        const size_t k = moves_.size();
        vals_.resize(k);
        // softmax_temp_fn(np.ones(k), 1, b): exp(1 + b) / sum
        for (size_t a = 0; a < k; ++a) vals_[a] = w[moves_[a]];
        const double s = npc::sum(vals_.data(), static_cast<std::ptrdiff_t>(k));
        for (size_t a = 0; a < k; ++a) vals_[a] = vals_[a] / s;
        const size_t idx = rng_.choice_p(vals_.data(), k, cdf_);
        from = moves_[idx];
        state_.play(from);
    }
    const Obj r = state_.objectives();
    ++advancement_;
    archive_.push_back({state_.path, r});
    if (trace_) {
        std::fprintf(trace_, "E %ld %016" PRIx64 " %016" PRIx64, advancement_, dbits(r[0]), dbits(r[1]));
        for (int c : state_.path) std::fprintf(trace_, " %d", c);
        std::fputc('\n', trace_);
    }
    return r;
}

template <class Space>
void ParetoMCTS<Space>::backpropagation(int node, const Obj& r) {
    const double c0 = std::min(std::max(r[0], 0.0), 1000.0), c1 = std::min(std::max(r[1], 0.0), 1000.0);
    for (int v = node; v >= 0; v = nodes_[v].parent) {
        Node& nd = nodes_[v];
        nd.colsum[0] += c0;
        nd.colsum[1] += c1;
        nd.n_vals += 2;
        nd.tail.push_back(c0);
        nd.tail.push_back(c1);  // the chunk size is even: a chunk can only complete here
        if (static_cast<std::ptrdiff_t>(nd.tail.size()) == npc::kReduceChunk) {
            nd.chunks_sum = nd.chunks_sum + npc::pairwise_sum(nd.tail.data(), npc::kReduceChunk);
            nd.tail.clear();
        }
    }
}

template <class Space>
void ParetoMCTS<Space>::prune_archive_and_record_hv() {
    auto get = [&](int i) -> const Obj& { return archive_[i].F; };
    pareto::first_front(static_cast<int>(archive_.size()), get, front_buf_, order_buf_);
    const auto kept = pareto::dedup_front(front_buf_, get);
    std::vector<MCTSSolution> next;
    next.reserve(kept.size());
    for (int i : kept) next.push_back(archive_[i]);
    archive_.swap(next);
    hv_evals_.push_back(advancement_);
    hv_history_.push_back(pareto::hypervolume(static_cast<int>(archive_.size()), get, space_.reference_point()));
}

template <class Space>
std::vector<MCTSSolution> ParetoMCTS<Space>::main_loop() {
    start_ = std::chrono::steady_clock::now();
    for (long it = 0; it < cfg_.n_iter; ++it) {
        if (elapsed() > max_time_) break;
        const int leaf = selection(0);
        const int expanded = expansion(leaf);
        for (int p = 0; p < cfg_.playouts_per_selection; ++p) {
            const Obj r = playout(expanded);
            backpropagation(expanded, r);
        }
        if (advancement_ % 1000 == 0) prune_archive_and_record_hv();
    }
    // result(): first non-dominated front of the archive (no de-duplication)
    std::vector<MCTSSolution> out;
    if (archive_.empty()) return out;
    pareto::first_front(static_cast<int>(archive_.size()), [&](int i) -> const Obj& { return archive_[i].F; },
                        front_buf_, order_buf_);
    for (int i : front_buf_) out.push_back(archive_[i]);
    return out;
}
