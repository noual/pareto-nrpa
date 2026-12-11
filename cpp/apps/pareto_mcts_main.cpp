// Command-line driver for the C++ Pareto-MCTS (search_algorithms/pareto_mcts.py::Pareto_UCT).
//
//   pareto_mcts [--search-space tsptw_moo|motsp|mocvrp] --instance NAME [--data-dir DIR]
//               [--n-iter 10000] [--C 1] [--playouts-per-selection 10] [--max-time 0] [--seed 0]
//               [--csv F] [--hv-csv F] [--dump F] [--trace F] [--quiet]
//
// Defaults are those of run/run_uct_moo.py (n_iter = 100000 // 10, C = 1, 10 playouts per
// selection, i.e. 100000 playouts).
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "common/fingerprint.hpp"
#include "search_algorithms/pareto_mcts.hpp"
#include "search_spaces/mocvrp/mocvrp_instance.hpp"
#include "search_spaces/mocvrp/mocvrp_node.hpp"
#include "search_spaces/motsp/motsp_instance.hpp"
#include "search_spaces/motsp/motsp_node.hpp"
#include "search_spaces/tsptw/tsptw_instance.hpp"
#include "search_spaces/tsptw/tsptw_node.hpp"

namespace {

struct Options {
    std::string search_space = "tsptw_moo", instance, data_dir, csv, hv_csv, dump, trace;
    bool quiet = false;
};

std::FILE* open_out(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    return f;
}

void usage() {
    std::fprintf(stderr,
                 "usage: pareto_mcts [--search-space tsptw_moo|motsp|mocvrp] --instance NAME [--data-dir DIR]\n"
                 "                   [--n-iter N] [--C C] [--playouts-per-selection P] [--max-time S] [--seed S]\n"
                 "                   [--csv F] [--hv-csv F] [--dump F] [--trace F] [--quiet]\n");
}

template <class Space>
void run(const Space& space, int n, const ParetoMCTSConfig& cfg, const Options& o) {
    ParetoMCTS<Space> algo(space, cfg);
    std::FILE* tf = o.trace.empty() ? nullptr : open_out(o.trace);
    algo.set_trace(tf);
    const auto t0 = std::chrono::steady_clock::now();
    const auto front = algo.main_loop();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (tf) std::fclose(tf);

    const auto& hv = algo.hypervolume_history();
    if (!o.quiet)
        std::printf("search_space=%s instance=%s n=%d seed=%" PRIu64 " playouts=%ld tree_nodes=%zu time=%.3fs "
                    "front_size=%zu final_hv=%.10g\n",
                    o.search_space.c_str(), o.instance.c_str(), n, cfg.seed, algo.advancement(), algo.tree_size(), secs,
                    front.size(), hv.empty() ? 0.0 : hv.back());
    if (!o.dump.empty()) {
        std::FILE* f = open_out(o.dump);
        std::fprintf(f, "advancement %ld\n", algo.advancement());
        for (size_t k = 0; k < hv.size(); ++k) std::fprintf(f, "H %zu %016" PRIx64 "\n", k, dbits(hv[k]));
        for (const auto& s : front) {
            std::fprintf(f, "R %016" PRIx64 " %016" PRIx64, dbits(s.F[0]), dbits(s.F[1]));
            for (int c : s.path) std::fprintf(f, " %d", c);
            std::fputc('\n', f);
        }
        std::fclose(f);
    }
    if (!o.csv.empty()) {
        std::FILE* f = open_out(o.csv);
        std::fprintf(f, "algorithm,seed,sequence,objective_1,objective_2\n");
        for (const auto& s : front) {
            std::fprintf(f, "Pareto-MCTS-cpp,%" PRIu64 ",\"[", cfg.seed);
            for (size_t k = 0; k < s.path.size(); ++k) std::fprintf(f, "%s%d", k ? ", " : "", s.path[k]);
            std::fprintf(f, "]\",%.17g,%.17g\n", s.F[0], s.F[1]);
        }
        std::fclose(f);
    }
    if (!o.hv_csv.empty()) {
        std::FILE* f = open_out(o.hv_csv);
        std::fprintf(f, "algorithm,seed,index,evaluations,hypervolume\n");
        const auto& ev = algo.hypervolume_evaluations();
        for (size_t k = 0; k < hv.size(); ++k)
            std::fprintf(f, "Pareto-MCTS-cpp,%" PRIu64 ",%zu,%ld,%.17g\n", cfg.seed, k, ev[k], hv[k]);
        std::fclose(f);
    }
}

}  // namespace

int main(int argc, char** argv) {
    ParetoMCTSConfig cfg;
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--search-space") o.search_space = next();
        else if (a == "--instance") o.instance = next();
        else if (a == "--data-dir") o.data_dir = next();
        else if (a == "--n-iter") cfg.n_iter = std::stol(next());
        else if (a == "--C") cfg.C = std::stod(next());
        else if (a == "--playouts-per-selection") cfg.playouts_per_selection = std::stoi(next());
        else if (a == "--max-time") cfg.max_time = std::stod(next());
        else if (a == "--seed") cfg.seed = std::stoull(next());
        else if (a == "--csv") o.csv = next();
        else if (a == "--hv-csv") o.hv_csv = next();
        else if (a == "--dump") o.dump = next();
        else if (a == "--trace") o.trace = next();
        else if (a == "--quiet") o.quiet = true;
        else { usage(); return 2; }
    }
    if (o.instance.empty()) { usage(); return 2; }

    try {
        if (o.search_space == "tsptw_moo") {
            if (o.data_dir.empty()) o.data_dir = "../data/tsptw";
            const TSPTWInstance inst = TSPTWInstance::load(o.data_dir, o.instance);
            run(TSPTWNodeSpace(inst), inst.n, cfg, o);
        } else if (o.search_space == "motsp") {
            if (o.data_dir.empty()) o.data_dir = "../data/motsp";
            const MOTSPInstance inst = MOTSPInstance::load(o.data_dir, o.instance);
            run(MOTSPNodeSpace(inst), inst.n, cfg, o);
        } else if (o.search_space == "mocvrp") {
            if (o.data_dir.empty()) o.data_dir = "../data/mocvrp";
            const MOCVRPInstance inst = MOCVRPInstance::load(o.data_dir, o.instance);
            run(MOCVRPNodeSpace(inst), inst.n, cfg, o);
        } else {
            usage();
            return 2;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
