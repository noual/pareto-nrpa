// Bi-objective CVRP instance (port of search_spaces/mocvrp/mocvrp_node.py::MOCVRPInstance):
// depot 0 and n customers in [0, 1)^2, integer demands, vehicle capacity, unlimited vehicles.
// Objectives: total distance and makespan (longest route). Files: data/mocvrp/<n>_<i>.txt,
// reference points in data/mocvrp/nadirs.json.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "common/types.hpp"

struct MOCVRPInstance {
    std::string name;
    int n = 0;                       // number of customers
    int n_nodes = 0;                 // n + 1 (node 0 is the depot)
    int capacity = 0;
    std::vector<double> xy;          // n_nodes*2
    std::vector<int> demand;         // n_nodes, demand[0] = 0
    std::vector<double> dist;        // n_nodes*n_nodes Euclidean distances
    std::vector<double> bias;        // n_nodes*n_nodes GNRPA bias: -10 * norm(dist)
    double nadir[2] = {0, 0};        // hypervolume reference point

    double d(int i, int j) const { return dist[static_cast<size_t>(i) * n_nodes + j]; }
    double b(int i, int j) const { return bias[static_cast<size_t>(i) * n_nodes + j]; }

    // (total distance, makespan) of a path 0 ... 0 ... 0, every 0 ending a route
    template <class Path>
    Obj objectives(const Path& path, size_t len) const {
        double total = 0.0, makespan = 0.0, route = 0.0;
        for (size_t k = 0; k + 1 < len; ++k) {
            const double e = d(path[k], path[k + 1]);
            total += e;
            route += e;
            if (path[k + 1] == 0) {
                if (route > makespan) makespan = route;
                route = 0.0;
            }
        }
        return {total, makespan};
    }

    // Split of a giant tour into capacity-feasible routes. Tokens: 0 the depot (ignored), 1..n the
    // customers, > n route separators. A separator closes the current route (if it is not empty);
    // a new route also starts whenever the next customer does not fit.
    void split(const Perm& x, std::vector<int>& path) const {
        path.assign(1, 0);
        int load = 0;
        for (int c : x) {
            if (c == 0) continue;
            if (c > n) {
                if (path.back() != 0) { path.push_back(0); load = 0; }
                continue;
            }
            if (load + demand[c] > capacity) { path.push_back(0); load = 0; }
            path.push_back(c);
            load += demand[c];
        }
        if (path.back() != 0) path.push_back(0);
    }

    // data_dir is the folder containing <name>.txt and nadirs.json
    static MOCVRPInstance load(const std::string& data_dir, const std::string& name);
};
