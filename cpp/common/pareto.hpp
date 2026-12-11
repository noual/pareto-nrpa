// Bi-objective Pareto utilities reproducing pymoo 0.6.1 behaviour exactly
// (including the ordering of indices inside fronts, which the algorithm relies on).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "common/types.hpp"

namespace pareto {

// pymoo Dominator.get_relation (no constraints): 1 if a dominates b, -1 if b dominates a, else 0
inline int relation(const Obj& a, const Obj& b) {
    int val = 0;
    for (int m = 0; m < 2; ++m) {
        if (a[m] < b[m]) {
            if (val == -1) return 0;
            val = 1;
        } else if (b[m] < a[m]) {
            if (val == 1) return 0;
            val = -1;
        }
    }
    return val;
}

// pymoo fast_non_dominated_sort; F accessed through get(i) -> const Obj&
template <class Get>
std::vector<std::vector<int>> fast_nds(int n, Get get) {
    std::vector<std::vector<int>> fronts;
    if (n == 0) return fronts;
    std::vector<std::vector<int>> is_dominating(n);
    std::vector<int> n_dominated(n, 0);
    std::vector<int> current;
    int n_ranked = 0;
    for (int i = 0; i < n; ++i) {
        const Obj& fi = get(i);
        for (int j = i + 1; j < n; ++j) {
            const int rel = relation(fi, get(j));
            if (rel == 1) { is_dominating[i].push_back(j); ++n_dominated[j]; }
            else if (rel == -1) { is_dominating[j].push_back(i); ++n_dominated[i]; }
        }
        if (n_dominated[i] == 0) { current.push_back(i); ++n_ranked; }
    }
    fronts.push_back(current);
    while (n_ranked < n) {
        std::vector<int> next;
        for (int i : current)
            for (int j : is_dominating[i])
                if (--n_dominated[j] == 0) { next.push_back(j); ++n_ranked; }
        fronts.push_back(next);
        current.swap(next);
    }
    return fronts;
}

// Duplicate filter used in pareto_nrpa.py on the first front: skip an element if its
// first objective equals the first objective of an already kept element AND its second
// objective equals the second objective of an already kept element.
// fast_nds(n, get)[0] (the non-dominated points, in increasing index order), in O(n log n):
// sort by (f0, f1); a point is dominated iff a point with the same f0 has a smaller f1, or a
// point with a smaller f0 has f1 <= its f1.
template <class Get>
void first_front(int n, Get get, std::vector<int>& out, std::vector<int>& order) {
    out.clear();
    order.resize(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const Obj& fa = get(a);
        const Obj& fb = get(b);
        return fa[0] < fb[0] || (fa[0] == fb[0] && fa[1] < fb[1]);
    });
    double best_before = std::numeric_limits<double>::infinity();  // min f1 over smaller f0
    bool any_before = false;
    for (int s = 0; s < n;) {
        int e = s;
        const double f0 = get(order[s])[0];
        while (e < n && get(order[e])[0] == f0) ++e;
        const double group_min = get(order[s])[1];
        for (int t = s; t < e; ++t) {
            const double f1 = get(order[t])[1];
            if (f1 > group_min) break;                        // same f0, larger f1: dominated
            if (any_before && best_before <= f1) continue;    // smaller f0, f1 <= : dominated
            out.push_back(order[t]);
        }
        if (!any_before || group_min < best_before) best_before = group_min;
        any_before = true;
        s = e;
    }
    std::sort(out.begin(), out.end());
}

template <class Get>
std::vector<int> dedup_front(const std::vector<int>& front, Get get) {
    std::vector<int> kept;
    kept.reserve(front.size());
    for (int f : front) {
        const Obj& el = get(f);
        bool in0 = false, in1 = false;
        for (int e : kept) if (get(e)[0] == el[0]) { in0 = true; break; }
        if (in0)
            for (int e : kept) if (get(e)[1] == el[1]) { in1 = true; break; }
        if (in0 && in1) continue;
        kept.push_back(f);
    }
    return kept;
}

// pymoo calc_crowding_distance (via FunctionalDiversity, filter_out_duplicates=False)
inline std::vector<double> crowding_distance(const std::vector<Obj>& F) {
    const int n = static_cast<int>(F.size());
    const double inf = std::numeric_limits<double>::infinity();
    if (n <= 2) return std::vector<double>(n, inf);
    std::vector<std::array<double, 2>> contrib(n);
    std::vector<int> I(n);
    for (int m = 0; m < 2; ++m) {
        std::iota(I.begin(), I.end(), 0);
        std::stable_sort(I.begin(), I.end(), [&](int a, int b) { return F[a][m] < F[b][m]; });
        double norm = F[I[n - 1]][m] - F[I[0]][m];
        if (norm == 0) norm = std::numeric_limits<double>::quiet_NaN();
        for (int k = 0; k < n; ++k) {
            const double hi = (k < n - 1) ? F[I[k + 1]][m] : inf;
            const double lo = (k > 0) ? F[I[k - 1]][m] : -inf;
            double dl = (F[I[k]][m] - lo) / norm;
            double dn = (hi - F[I[k]][m]) / norm;
            if (std::isnan(dl)) dl = 0.0;
            if (std::isnan(dn)) dn = 0.0;
            contrib[I[k]][m] = dl + dn;
        }
    }
    std::vector<double> cd(n);
    for (int i = 0; i < n; ++i) cd[i] = (contrib[i][0] + contrib[i][1]) / 2.0;
    return cd;
}

// RankAndCrowding().do(problem, pop) followed by .get("crowding"): crowding distances
// listed in *survivor* order (fronts concatenated), which is what pareto_nrpa.py zips
// with the population.
template <class Get>
std::vector<double> rank_and_crowding(int n, Get get) {
    std::vector<double> out;
    out.reserve(n);
    for (const auto& front : fast_nds(n, get)) {
        std::vector<Obj> Ff;
        Ff.reserve(front.size());
        for (int i : front) Ff.push_back(get(i));
        const std::vector<double> cd = crowding_distance(Ff);
        out.insert(out.end(), cd.begin(), cd.end());
    }
    return out;
}

// pymoo Hypervolume(ref_point, norm_ref_point=False, zero_to_one=False).do(F):
// first front of F, then the vendored Fonseca et al. algorithm (2-D branch).
template <class Get>
double hypervolume(int n, Get get, const double ref[2]) {
    if (n == 0) return 0.0;
    const std::vector<int> nd = fast_nds(n, get).front();
    std::vector<Obj> pts;
    for (int i : nd) {
        const Obj& p = get(i);
        if (!(p[0] > ref[0]) && !(p[1] > ref[1])) pts.push_back(p);
    }
    if (ref[0] != 0 || ref[1] != 0)
        for (auto& p : pts) p = {p[0] - ref[0], p[1] - ref[1]};
    if (pts.empty()) return 0.0;
    // preProcess: list 0 sorted by (x, original index); list 1 sorted by (y, position in list 0)
    std::vector<int> o0(pts.size());
    std::iota(o0.begin(), o0.end(), 0);
    std::stable_sort(o0.begin(), o0.end(), [&](int a, int b) { return pts[a][0] < pts[b][0]; });
    std::vector<int> o1 = o0;
    std::stable_sort(o1.begin(), o1.end(), [&](int a, int b) { return pts[a][1] < pts[b][1]; });
    // hvRecursive(dimIndex = 1)
    double hvol = 0.0;
    const Obj* q = &pts[o1[0]];
    double h = (*q)[0];
    for (size_t k = 1; k < o1.size(); ++k) {
        const Obj& p = pts[o1[k]];
        hvol += h * ((*q)[1] - p[1]);
        if (p[0] < h) h = p[0];
        q = &p;
    }
    hvol += h * (*q)[1];
    return hvol;
}

}  // namespace pareto
