#include "search_spaces/tsptw/tsptw_instance.hpp"

#include "common/io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

// Minimal .npy reader for a C-ordered little-endian float64 2-D array.
std::vector<double> load_npy_f8(const std::string& path, int expected_n) {
    std::string raw = read_file(path, true);
    if (raw.size() < 10 || raw.compare(0, 6, "\x93NUMPY") != 0) throw std::runtime_error("not a .npy file: " + path);
    const unsigned char major = static_cast<unsigned char>(raw[6]);
    size_t header_len, offset;
    if (major == 1) {
        header_len = static_cast<unsigned char>(raw[8]) | (static_cast<unsigned char>(raw[9]) << 8);
        offset = 10;
    } else {
        header_len = 0;
        for (int k = 0; k < 4; ++k) header_len |= static_cast<size_t>(static_cast<unsigned char>(raw[8 + k])) << (8 * k);
        offset = 12;
    }
    const std::string header = raw.substr(offset, header_len);
    if (header.find("'<f8'") == std::string::npos) throw std::runtime_error(path + ": expected dtype <f8");
    if (header.find("'fortran_order': False") == std::string::npos) throw std::runtime_error(path + ": expected C order");
    const size_t count = static_cast<size_t>(expected_n) * expected_n;
    const size_t data_off = offset + header_len;
    if (raw.size() - data_off != count * sizeof(double)) throw std::runtime_error(path + ": unexpected shape");
    std::vector<double> out(count);
    std::memcpy(out.data(), raw.data() + data_off, count * sizeof(double));
    return out;
}

}  // namespace

TSPTWInstance TSPTWInstance::load(const std::string& data_dir, const std::string& name) {
    TSPTWInstance I;
    I.name = name;

    // parse_file(path, kind="euclidean")
    std::istringstream in(read_file(data_dir + "/SolomonTSPTW/" + name + ".txt"));
    std::string line;
    std::getline(in, line);
    I.n = std::stoi(line);
    const int n = I.n;
    std::vector<std::vector<double>> rows;
    while (static_cast<int>(rows.size()) < n && std::getline(in, line)) {
        std::istringstream ls(line);
        std::vector<double> vals;
        std::string tok;
        while (ls >> tok) vals.push_back(std::strtod(tok.c_str(), nullptr));
        if (vals.empty()) continue;  // pandas skips blank lines
        if (vals.size() < 7) throw std::runtime_error("bad line in instance: " + line);
        rows.push_back(vals);
    }
    if (static_cast<int>(rows.size()) != n) throw std::runtime_error("instance has fewer rows than announced");

    I.travel.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const double dx = rows[i][1] - rows[j][1], dy = rows[i][2] - rows[j][2];
            I.travel[static_cast<size_t>(i) * n + j] = std::sqrt(dx * dx + dy * dy) + rows[i][6];
        }
    I.tw_open.resize(n);
    I.tw_close.resize(n);
    I.service.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        I.tw_open[i] = static_cast<long>(rows[i][4]);
        I.tw_close[i] = static_cast<long>(rows[i][5]);
    }

    I.cost = load_npy_f8(data_dir + "/SecondaryCost/" + name + ".npy", n);

    // GNRPA bias: b[(i, j)] = -10 * (d_ij - min) / (max - min)
    const double mx = *std::max_element(I.travel.begin(), I.travel.end());
    const double mn = *std::min_element(I.travel.begin(), I.travel.end());
    I.bias.resize(I.travel.size());
    for (size_t k = 0; k < I.travel.size(); ++k) I.bias[k] = (-10.0 * (I.travel[k] - mn)) / (mx - mn);

    load_nadir(data_dir + "/SolomonTSPTW/nadirs.json", name, I.nadir);
    return I;
}
