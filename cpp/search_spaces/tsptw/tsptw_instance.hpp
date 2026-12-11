// MO-TSPTW instance data: Solomon instance, secondary cost matrix, GNRPA bias and the
// hypervolume reference point (search_spaces/tsptw/tsptw_node.py, data/tsptw/).
#pragma once

#include <string>
#include <vector>

struct TSPTWInstance {
    std::string name;
    int n = 0;
    std::vector<double> travel;     // n*n, travel_matrix (distance + service time of origin)
    std::vector<double> cost;       // n*n, secondary cost matrix (SecondaryCost/<name>.npy)
    std::vector<double> bias;       // n*n, GNRPA bias b[(i, j)]
    std::vector<long> tw_open;      // e_i
    std::vector<long> tw_close;     // l_i
    std::vector<double> service;    // cities_data[i]['service_time'] (always 0)
    double nadir[2] = {0, 0};       // reference point for the hypervolume

    double tm(int i, int j) const { return travel[static_cast<size_t>(i) * n + j]; }
    double cm(int i, int j) const { return cost[static_cast<size_t>(i) * n + j]; }
    double b(int i, int j) const { return bias[static_cast<size_t>(i) * n + j]; }

    // data_dir is the folder containing SolomonTSPTW/ and SecondaryCost/
    static TSPTWInstance load(const std::string& data_dir, const std::string& name);
};
