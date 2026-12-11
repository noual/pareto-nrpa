#include "search_spaces/motsp/motsp_instance.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

#include "common/io.hpp"

namespace {

// euclidean_matrix(xy): sqrt(dx*dx + dy*dy), same operation order as numpy
std::vector<double> euclidean(const std::vector<double>& coords, int n, int cx, int cy) {
    std::vector<double> d(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const double dx = coords[4 * i + cx] - coords[4 * j + cx];
            const double dy = coords[4 * i + cy] - coords[4 * j + cy];
            d[static_cast<size_t>(i) * n + j] = std::sqrt(dx * dx + dy * dy);
        }
    return d;
}

}  // namespace

MOTSPInstance MOTSPInstance::load(const std::string& data_dir, const std::string& name) {
    MOTSPInstance I;
    I.name = name;
    std::istringstream in(read_file(data_dir + "/" + name + ".txt"));
    if (!(in >> I.n) || I.n < 2) throw std::runtime_error("bad MOTSP instance " + name);
    const int n = I.n;
    I.coords.resize(static_cast<size_t>(n) * 4);
    std::string tok;
    for (auto& v : I.coords) {
        if (!(in >> tok)) throw std::runtime_error("MOTSP instance " + name + " is truncated");
        v = std::strtod(tok.c_str(), nullptr);
    }
    I.d1 = euclidean(I.coords, n, 0, 1);
    I.d2 = euclidean(I.coords, n, 2, 3);

    // bias = -5 * (normalized(d1) + normalized(d2)), normalized(d) = (d - min) / (max - min)
    const auto [mn1, mx1] = std::minmax_element(I.d1.begin(), I.d1.end());
    const auto [mn2, mx2] = std::minmax_element(I.d2.begin(), I.d2.end());
    const double lo1 = *mn1, r1 = *mx1 - *mn1, lo2 = *mn2, r2 = *mx2 - *mn2;
    I.bias.resize(I.d1.size());
    for (size_t k = 0; k < I.d1.size(); ++k) I.bias[k] = -5.0 * ((I.d1[k] - lo1) / r1 + (I.d2[k] - lo2) / r2);

    load_nadir(data_dir + "/nadirs.json", std::to_string(n), I.nadir);
    return I;
}
