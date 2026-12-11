// Bi-objective Euclidean TSP instance (port of search_spaces/motsp/motsp_node.py::MOTSPInstance):
// each city has two 2-D coordinates in [0, 1)^2; objective k is the tour length measured with
// the k-th coordinates. Files: data/motsp/<n>_<i>.txt, reference points in data/motsp/nadirs.json.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "common/types.hpp"

struct MOTSPInstance {
    std::string name;
    int n = 0;                       // number of cities (city 0 is the start)
    std::vector<double> coords;      // n*4: x1 y1 x2 y2
    std::vector<double> d1, d2;      // n*n Euclidean distances in each coordinate space
    std::vector<double> bias;        // n*n GNRPA bias: -5 * (norm(d1) + norm(d2))
    double nadir[2] = {0, 0};        // hypervolume reference point

    double dist1(int i, int j) const { return d1[static_cast<size_t>(i) * n + j]; }
    double dist2(int i, int j) const { return d2[static_cast<size_t>(i) * n + j]; }
    double b(int i, int j) const { return bias[static_cast<size_t>(i) * n + j]; }

    // (tour length under d1, tour length under d2) of path[0] -> path[1] -> ... -> path.back()
    template <class Path>
    Obj objectives(const Path& path, size_t len) const {
        double f1 = 0.0, f2 = 0.0;
        for (size_t k = 0; k + 1 < len; ++k) {
            f1 += dist1(path[k], path[k + 1]);
            f2 += dist2(path[k], path[k + 1]);
        }
        return {f1, f2};
    }

    // data_dir is the folder containing <name>.txt and nadirs.json
    static MOTSPInstance load(const std::string& data_dir, const std::string& name);
};
