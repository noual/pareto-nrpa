// pymoo permutation operators used by the baselines (OrderCrossover, InversionMutation),
// reproducing pymoo 0.6.1 draw for draw, plus an insertion mutation (--mutation insertion).
#pragma once

#include <algorithm>
#include <utility>
#include <vector>

#include "common/rng.hpp"
#include "common/types.hpp"

// pymoo.operators.crossover.ox.random_sequence: sorted first two items of permutation(n)
inline std::pair<int, int> random_sequence(int n, NumpyLegacyRandom& rng, std::vector<int>& buf) {
    rng.permutation(static_cast<size_t>(n), buf);
    return {std::min(buf[0], buf[1]), std::max(buf[0], buf[1])};
}

// pymoo.operators.crossover.ox.ox (shift=False)
inline Perm ox(const Perm& receiver, const Perm& donor, int start, int end) {
    const int n = static_cast<int>(receiver.size());
    std::vector<char> in_donation(static_cast<size_t>(*std::max_element(donor.begin(), donor.end())) + 1, 0);
    for (int k = start; k <= end; ++k) in_donation[donor[k]] = 1;
    std::vector<int> y;
    y.reserve(n);
    for (int v : receiver)
        if (v >= static_cast<int>(in_donation.size()) || !in_donation[v]) y.push_back(v);
    Perm out;
    out.reserve(n);
    const int s = std::min(start, static_cast<int>(y.size()));
    out.insert(out.end(), y.begin(), y.begin() + s);
    out.insert(out.end(), donor.begin() + start, donor.begin() + end + 1);
    out.insert(out.end(), y.begin() + s, y.end());
    return out;
}

// Crossover.do + OrderCrossover._do (prob 0.9, two offspring per mating). Offspring are
// returned as pymoo does: all first children, then all second children.
inline std::vector<Perm> order_crossover(const std::vector<std::pair<const Perm*, const Perm*>>& parents, int n_var,
                                         NumpyLegacyRandom& rng, std::vector<int>& buf) {
    const size_t m = parents.size();
    std::vector<char> cross(m);
    bool any = false;
    for (size_t i = 0; i < m; ++i) { cross[i] = rng.random() < 0.9; any |= cross[i] != 0; }
    std::vector<Perm> y0(m), y1(m);
    if (any)
        for (size_t i = 0; i < m; ++i) {
            const auto seq = random_sequence(n_var, rng, buf);
            y0[i] = ox(*parents[i].first, *parents[i].second, seq.first, seq.second);
            y1[i] = ox(*parents[i].second, *parents[i].first, seq.first, seq.second);
        }
    std::vector<Perm> off;
    off.reserve(2 * m);
    for (size_t i = 0; i < m; ++i) off.push_back(cross[i] ? y0[i] : *parents[i].first);
    for (size_t i = 0; i < m; ++i) off.push_back(cross[i] ? y1[i] : *parents[i].second);
    return off;
}

// Mutation.do + InversionMutation._do (prob 1.0), in place
inline void inversion_mutation(std::vector<Perm>& off, NumpyLegacyRandom& rng, std::vector<int>& buf) {
    for (auto& y : off) {
        if (rng.random() < 1.0) {
            const auto seq = random_sequence(static_cast<int>(y.size()), rng, buf);
            std::reverse(y.begin() + seq.first, y.begin() + seq.second + 1);
        }
    }
    for (size_t i = 0; i < off.size(); ++i) rng.random();  // np.random.random(n_mut) <= 1.0
}

// Insertion mutation (prob 1.0), in place: two distinct positions i, j are drawn (first two items
// of a random permutation, unsorted), and the element at position i is removed and reinserted at
// position j. No pymoo/Python counterpart: same draw structure as inversion_mutation.
inline void insertion_mutation(std::vector<Perm>& off, NumpyLegacyRandom& rng, std::vector<int>& buf) {
    for (auto& y : off) {
        if (rng.random() < 1.0) {
            rng.permutation(y.size(), buf);
            const int i = buf[0], j = buf[1];
            if (i < j) std::rotate(y.begin() + i, y.begin() + i + 1, y.begin() + j + 1);
            else std::rotate(y.begin() + j, y.begin() + i, y.begin() + i + 1);
        }
    }
    for (size_t i = 0; i < off.size(); ++i) rng.random();
}
