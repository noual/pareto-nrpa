// Command-line driver for the C++ ports of NSGA-II, MOEA/D, SMS-EMOA, PLS and MPLS.
//
//   moo_baselines --algo nsga2|moead|smsemoa|pls|mpls [--search-space tsptw_moo|motsp|mocvrp]
//                 --instance NAME [--data-dir DIR]
//                 [--n-iter 100000] [--pop-size 250] [--n-offsprings 25] [--n-restarts 25]
//                 [--max-time 0] [--seed 0] [--csv F] [--hv-csv F] [--dump F] [--trace F] [--quiet]
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

#include "common/fingerprint.hpp"
#include "search_algorithms/moead.hpp"
#include "search_algorithms/nsga2.hpp"
#include "search_algorithms/pareto_local_search.hpp"
#include "search_algorithms/sms_emoa.hpp"
#include "search_spaces/mocvrp/mocvrp_instance.hpp"
#include "search_spaces/mocvrp/mocvrp_problem.hpp"
#include "search_spaces/motsp/motsp_instance.hpp"
#include "search_spaces/motsp/motsp_problem.hpp"
#include "search_spaces/tsptw/tsptw_instance.hpp"
#include "search_spaces/tsptw/tsptw_problem.hpp"

namespace {

struct Front {
    std::vector<Perm> X;
    std::vector<Obj> F;
};

void usage() {
    std::fprintf(stderr,
                 "usage: moo_baselines --algo nsga2|moead|smsemoa|pls|mpls [--search-space tsptw_moo|motsp|mocvrp]\n"
                 "                     --instance NAME [--data-dir DIR]\n"
                 "                     [--n-iter N] [--pop-size P] [--n-offsprings K] [--n-restarts R]\n"
                 "                     [--mutation inversion|insertion]  (NSGA-II, SMS-EMOA, MOEA/D; default inversion)\n"
                 "                     [--max-time S] [--seed S] [--csv F] [--hv-csv F] [--dump F] [--trace F] [--quiet]\n");
}

std::FILE* open_out(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    std::string algo, search_space = "tsptw_moo", instance, data_dir, csv, hv_csv, dump, trace, mutation = "inversion";
    long n_iter = 100000;
    int pop_size = 250, n_offsprings = 25, n_restarts = 25;
    double max_time = 0.0;
    uint64_t seed = 0;
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--algo") algo = next();
        else if (a == "--search-space") search_space = next();
        else if (a == "--instance") instance = next();
        else if (a == "--data-dir") data_dir = next();
        else if (a == "--n-iter") n_iter = std::stol(next());
        else if (a == "--pop-size") pop_size = std::stoi(next());
        else if (a == "--n-offsprings") n_offsprings = std::stoi(next());
        else if (a == "--n-restarts") n_restarts = std::stoi(next());
        else if (a == "--mutation") mutation = next();
        else if (a == "--max-time") max_time = std::stod(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--csv") csv = next();
        else if (a == "--hv-csv") hv_csv = next();
        else if (a == "--dump") dump = next();
        else if (a == "--trace") trace = next();
        else if (a == "--quiet") quiet = true;
        else { usage(); return 2; }
    }
    if (algo.empty() || instance.empty()) { usage(); return 2; }

    try {
        // the instance objects must outlive the problem that refers to them
        std::unique_ptr<TSPTWInstance> tsptw;
        std::unique_ptr<MOTSPInstance> motsp;
        std::unique_ptr<MOCVRPInstance> mocvrp;
        std::unique_ptr<PermutationProblem> problem_ptr;
        if (search_space == "tsptw_moo") {
            tsptw = std::make_unique<TSPTWInstance>(TSPTWInstance::load(data_dir.empty() ? "../data/tsptw" : data_dir, instance));
            problem_ptr = std::make_unique<TSPTWProblem>(*tsptw);
        } else if (search_space == "motsp") {
            motsp = std::make_unique<MOTSPInstance>(MOTSPInstance::load(data_dir.empty() ? "../data/motsp" : data_dir, instance));
            problem_ptr = std::make_unique<MOTSPProblem>(*motsp);
        } else if (search_space == "mocvrp") {
            mocvrp = std::make_unique<MOCVRPInstance>(MOCVRPInstance::load(data_dir.empty() ? "../data/mocvrp" : data_dir, instance));
            problem_ptr = std::make_unique<MOCVRPProblem>(*mocvrp);
        } else {
            usage();
            return 2;
        }
        const PermutationProblem& problem = *problem_ptr;
        std::FILE* tf = trace.empty() ? nullptr : open_out(trace);
        Front front;
        std::vector<double> hv;
        std::vector<long> hv_evals;  // evaluations when each hypervolume was recorded
        long evals = 0, dump_evals = 0;
        const auto t0 = std::chrono::steady_clock::now();

        if (algo == "pls" || algo == "mpls") {
            PLSConfig cfg;
            cfg.n_iter = n_iter;
            cfg.max_time = max_time;
            cfg.seed = seed;
            cfg.n_restarts = algo == "mpls" ? n_restarts : 0;
            ParetoLocalSearch pls(problem, cfg);
            pls.set_trace(tf);
            for (int id : pls.main_loop()) { front.X.push_back(pls.X(id)); front.F.push_back(pls.F(id)); }
            hv = pls.hypervolume_history();
            hv_evals = pls.hypervolume_evaluations();
            evals = pls.total_evaluations();
            dump_evals = pls.fn_evaluations();  // Python's counter (reset at each MPLS restart)
        } else {
            GAConfig cfg;
            cfg.pop_size = pop_size;
            cfg.n_offsprings = n_offsprings;
            cfg.n_max_evals = n_iter;
            cfg.max_time = max_time;
            cfg.seed = seed;
            if (mutation == "insertion") cfg.mutation = GAConfig::Mutation::Insertion;
            else if (mutation != "inversion") { usage(); return 2; }
            std::unique_ptr<GABase> ga;
            if (algo == "nsga2") ga = std::make_unique<NSGA2>(problem, cfg);
            else if (algo == "smsemoa") ga = std::make_unique<SMSEMOA>(problem, cfg);
            else if (algo == "moead") ga = std::make_unique<MOEAD>(problem, cfg);
            else { usage(); return 2; }
            ga->set_trace(tf);
            ga->run();
            for (const auto& ind : ga->optimum()) { front.X.push_back(ind.X); front.F.push_back(ind.F); }
            hv = ga->hypervolume_history();
            hv_evals = ga->hypervolume_evaluations();
            evals = ga->n_eval();
            dump_evals = evals;
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (tf) std::fclose(tf);

        if (!quiet)
            std::printf("algo=%s search_space=%s instance=%s n_var=%d seed=%" PRIu64 "%s%s evaluations=%ld time=%.3fs front_size=%zu final_hv=%.10g\n",
                        algo.c_str(), search_space.c_str(), instance.c_str(), problem.n_var(), seed,
                        (algo == "pls" || algo == "mpls") ? "" : " mutation=", (algo == "pls" || algo == "mpls") ? "" : mutation.c_str(),
                        evals, secs, front.F.size(), hv.empty() ? 0.0 : hv.back());
        if (!dump.empty()) {
            std::FILE* f = open_out(dump);
            std::fprintf(f, "evaluations %ld\n", dump_evals);
            for (size_t k = 0; k < hv.size(); ++k) std::fprintf(f, "H %zu %016" PRIx64 "\n", k, dbits(hv[k]));
            for (size_t i = 0; i < front.F.size(); ++i) {
                std::fprintf(f, "R %016" PRIx64 " %016" PRIx64, dbits(front.F[i][0]), dbits(front.F[i][1]));
                for (int c : front.X[i]) std::fprintf(f, " %d", c);
                std::fputc('\n', f);
            }
            std::fclose(f);
        }
        if (!csv.empty()) {
            std::FILE* f = open_out(csv);
            std::fprintf(f, "algorithm,seed,sequence,objective_1,objective_2\n");
            for (size_t i = 0; i < front.F.size(); ++i) {
                std::fprintf(f, "%s-cpp,%" PRIu64 ",\"[", algo.c_str(), seed);
                for (size_t k = 0; k < front.X[i].size(); ++k) std::fprintf(f, "%s%d", k ? ", " : "", front.X[i][k]);
                std::fprintf(f, "]\",%.17g,%.17g\n", front.F[i][0], front.F[i][1]);
            }
            std::fclose(f);
        }
        if (!hv_csv.empty()) {
            std::FILE* f = open_out(hv_csv);
            std::fprintf(f, "algorithm,seed,index,evaluations,hypervolume\n");
            for (size_t k = 0; k < hv.size(); ++k)
                std::fprintf(f, "%s-cpp,%" PRIu64 ",%zu,%ld,%.17g\n", algo.c_str(), seed, k, hv_evals[k], hv[k]);
            std::fclose(f);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
