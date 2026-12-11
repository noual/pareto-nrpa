#include "search_spaces/mocvrp/mocvrp_instance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

#include "common/io.hpp"

MOCVRPInstance MOCVRPInstance::load(const std::string& data_dir, const std::string& name) {
    MOCVRPInstance I;
    I.name = name;
    std::istringstream in(read_file(data_dir + "/" + name + ".txt"));
    if (!(in >> I.n >> I.capacity) || I.n < 1) throw std::runtime_error("bad MOCVRP instance " + name);
    I.n_nodes = I.n + 1;
    const int N = I.n_nodes;
    I.xy.resize(static_cast<size_t>(N) * 2);
    I.demand.resize(N);
    std::string tx, ty;
    for (int i = 0; i < N; ++i) {
        if (!(in >> tx >> ty >> I.demand[i])) throw std::runtime_error("MOCVRP instance " + name + " is truncated");
        I.xy[2 * i] = std::strtod(tx.c_str(), nullptr);
        I.xy[2 * i + 1] = std::strtod(ty.c_str(), nullptr);
    }
    for (int i = 1; i < N; ++i)
        if (I.demand[i] > I.capacity) throw std::runtime_error("MOCVRP instance " + name + ": demand above capacity");

    // euclidean_matrix(xy): sqrt(dx*dx + dy*dy), same operation order as numpy
    I.dist.resize(static_cast<size_t>(N) * N);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            const double dx = I.xy[2 * i] - I.xy[2 * j], dy = I.xy[2 * i + 1] - I.xy[2 * j + 1];
            I.dist[static_cast<size_t>(i) * N + j] = std::sqrt(dx * dx + dy * dy);
        }
    // bias = -10 * (d - min) / (max - min)
    const auto [mn, mx] = std::minmax_element(I.dist.begin(), I.dist.end());
    const double lo = *mn, r = *mx - *mn;
    I.bias.resize(I.dist.size());
    for (size_t k = 0; k < I.dist.size(); ++k) I.bias[k] = (-10.0 * (I.dist[k] - lo)) / r;

    load_nadir(data_dir + "/nadirs.json", std::to_string(I.n), I.nadir);
    return I;
}
