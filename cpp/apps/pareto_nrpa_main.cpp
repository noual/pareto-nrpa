// Command-line driver for the C++ Pareto-NRPA.
//
//   pareto_nrpa [--search-space tsptw_moo|motsp|mocvrp] --instance NAME [--data-dir DIR]
//               [--level 4] [--n-iter 100000] [--alpha 0.5] [--n-policies 4] [--softmax-temp 1]
//               [--max-time 0] [--seed 0]
//               [--csv results.csv] [--hv-csv hv.csv]          human-readable outputs
//               [--dump out.txt] [--trace trace.txt]           exact (bit-level) outputs
//               [--policies pol.txt] [--dump-instance inst.txt]
//
// Instances: tsptw_moo rc_201.1 (data/tsptw), motsp 20_0 / 50_3 / 100_9 (data/motsp),
// mocvrp 20_0 / 50_3 / 100_9 (data/mocvrp).
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "common/fingerprint.hpp"
#include "search_algorithms/pareto_nrpa/pareto_nrpa.hpp"
#include "search_spaces/mocvrp/mocvrp_instance.hpp"
#include "search_spaces/mocvrp/mocvrp_node.hpp"
#include "search_spaces/motsp/motsp_instance.hpp"
#include "search_spaces/motsp/motsp_node.hpp"
#include "search_spaces/tsptw/tsptw_instance.hpp"
#include "search_spaces/tsptw/tsptw_node.hpp"

namespace {

struct Options {
    std::string search_space = "tsptw_moo", instance, data_dir;
    std::string csv, hv_csv, dump, trace, policies, dump_instance;
    bool quiet = false;
};

std::FILE* open_out(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    return f;
}

void usage() {
    std::fprintf(stderr,
                 "usage: pareto_nrpa [--search-space tsptw_moo|motsp|mocvrp] --instance NAME [--data-dir DIR]\n"
                 "                   [--level L] [--n-iter N] [--alpha A] [--n-policies P] [--softmax-temp T]\n"
                 "                   [--max-time S] [--seed S] [--csv F] [--hv-csv F] [--dump F] [--trace F]\n"
                 "                   [--policies F] [--dump-instance F] [--quiet]\n");
}

template <class Space>
void run(const Space& space, int n, const ParetoNRPAConfig& cfg, const Options& o) {
    if (!o.dump_instance.empty()) {
        std::FILE* f = open_out(o.dump_instance);
        space.dump(f);
        std::fclose(f);
    }

    ParetoNRPA<Space> algo(space, cfg);
    std::FILE* tf = o.trace.empty() ? nullptr : open_out(o.trace);
    algo.set_trace(tf);

    const auto t0 = std::chrono::steady_clock::now();
    const Population front = algo.main_loop();
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (tf) std::fclose(tf);

    const auto& hv = algo.hypervolume_history();
    if (!o.quiet) {
        std::printf("search_space=%s instance=%s n=%d level=%d n_iter/level=%d seed=%" PRIu64 "\n",
                    o.search_space.c_str(), o.instance.c_str(), n, cfg.level, algo.n_iter(), cfg.seed);
        std::printf("playouts=%ld time=%.3fs front_size=%zu final_hv=%.10g\n", algo.advancement(), secs,
                    front.size(), hv.empty() ? 0.0 : hv.back());
    }

    if (!o.dump.empty()) {
        std::FILE* f = open_out(o.dump);
        std::fprintf(f, "n_iter %d\nadvancement %ld\n", algo.n_iter(), algo.advancement());
        for (size_t k = 0; k < hv.size(); ++k) std::fprintf(f, "H %zu %016" PRIx64 "\n", k, dbits(hv[k]));
        for (const auto& ind : front) {
            std::fprintf(f, "R %d %016" PRIx64 " %016" PRIx64, ind.P, dbits(ind.F[0]), dbits(ind.F[1]));
            for (int c : ind.X) std::fprintf(f, " %d", c);
            std::fputc('\n', f);
        }
        const auto& pm = algo.policy_manager();
        for (size_t p = 0; p < pm.weights.size(); ++p) std::fprintf(f, "W %zu %016" PRIx64 "\n", p, dbits(pm.weights[p]));
        std::fclose(f);
    }
    if (!o.policies.empty()) {
        std::FILE* f = open_out(o.policies);
        const auto& pm = algo.policy_manager();
        for (size_t p = 0; p < pm.policies.size(); ++p)
            for (size_t c = 0; c < pm.policies[p].size(); ++c)
                std::fprintf(f, "%zu %zu %.17g\n", p, c, pm.policies[p][c]);
        std::fclose(f);
    }
    if (!o.csv.empty()) {
        std::FILE* f = open_out(o.csv);
        std::fprintf(f, "algorithm,seed,sequence,objective_1,objective_2,policy\n");
        for (const auto& ind : front) {
            std::fprintf(f, "Pareto-NRPA-cpp,%" PRIu64 ",\"[", cfg.seed);
            for (size_t k = 0; k < ind.X.size(); ++k) std::fprintf(f, "%s%d", k ? ", " : "", ind.X[k]);
            std::fprintf(f, "]\",%.17g,%.17g,%d\n", ind.F[0], ind.F[1], ind.P);
        }
        std::fclose(f);
    }
    if (!o.hv_csv.empty()) {
        std::FILE* f = open_out(o.hv_csv);
        std::fprintf(f, "algorithm,seed,index,evaluations,hypervolume\n");
        for (size_t k = 0; k < hv.size(); ++k)  // recorded every 1000 playouts
            std::fprintf(f, "Pareto-NRPA-cpp,%" PRIu64 ",%zu,%zu,%.17g\n", cfg.seed, k, (k + 1) * 1000, hv[k]);
        std::fclose(f);
    }
}

}  // namespace

int main(int argc, char** argv) {
    ParetoNRPAConfig cfg;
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
        else if (a == "--level") cfg.level = std::stoi(next());
        else if (a == "--n-iter") cfg.n_iter = std::stol(next());
        else if (a == "--alpha") cfg.alpha = std::stod(next());
        else if (a == "--n-policies") cfg.n_policies = std::stoi(next());
        else if (a == "--softmax-temp") cfg.softmax_temp = std::stod(next());
        else if (a == "--max-time") cfg.max_time = std::stod(next());
        else if (a == "--seed") cfg.seed = std::stoull(next());
        else if (a == "--csv") o.csv = next();
        else if (a == "--hv-csv") o.hv_csv = next();
        else if (a == "--dump") o.dump = next();
        else if (a == "--trace") o.trace = next();
        else if (a == "--policies") o.policies = next();
        else if (a == "--dump-instance") o.dump_instance = next();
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
