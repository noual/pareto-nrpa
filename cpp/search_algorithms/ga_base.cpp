#include "search_algorithms/ga_base.hpp"

#include <cinttypes>
#include <cmath>
#include <limits>

GABase::GABase(const PermutationProblem& problem, const GAConfig& cfg) : problem_(problem), cfg_(cfg) {
    rng_.seed(static_cast<uint32_t>(cfg.seed));
}

void GABase::run() {
    start_ = std::chrono::steady_clock::now();
    n_gen_ = 1;
    initialize();
    post_advance();
    while (perc_ < 1.0) {
        if (!step()) force_termination_ = true;
        post_advance();
    }
}

std::vector<GAIndividual> GABase::initialization(int n_samples, bool eliminate_duplicates) {
    std::vector<GAIndividual> pop;
    for (int i = 0; i < n_samples; ++i) {
        GAIndividual ind;
        ind.X = problem_.sample(rng_);
        problem_.repair(ind.X);
        if (eliminate_duplicates) {
            bool dup = false;
            for (const auto& o : pop) if (o.X == ind.X) { dup = true; break; }
            if (dup) continue;
        }
        pop.push_back(std::move(ind));
    }
    return pop;
}

void GABase::evaluate(std::vector<GAIndividual>& pop) {
    for (auto& ind : pop) ind.F = problem_.evaluate(ind.X);
    n_eval_ += static_cast<long>(pop.size());
}

std::vector<Perm> GABase::crossover(const std::vector<std::pair<const Perm*, const Perm*>>& parents) {
    return order_crossover(parents, problem_.n_var(), rng_, perm_buf_);
}

void GABase::mutate(std::vector<Perm>& off) {
    if (cfg_.mutation == GAConfig::Mutation::Insertion) insertion_mutation(off, rng_, perm_buf_);
    else inversion_mutation(off, rng_, perm_buf_);
}

void GABase::post_advance() {
    set_optimum();
    if (force_termination_) perc_ = 1.0;
    else if (cfg_.max_time > 0)
        perc_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count() / cfg_.max_time;
    else perc_ = static_cast<double>(n_eval_) / static_cast<double>(cfg_.n_max_evals);

    // MyCallback.notify: hypervolume of the (filtered) population
    std::vector<Obj> F;
    for (const auto& ind : pop_) if (hv_filter(ind)) F.push_back(ind.F);
    const double hv = F.empty() ? 0.0
        : pareto::hypervolume(static_cast<int>(F.size()), [&](int i) -> const Obj& { return F[i]; }, problem_.reference_point());
    hv_history_.push_back(hv);
    hv_evals_.push_back(n_eval_);
    if (trace_) {
        const uint32_t crc = population_crc(pop_.size(), [&](size_t i) -> const Perm& { return pop_[i].X; },
                                            [&](size_t i) -> const Obj& { return pop_[i].F; });
        std::fprintf(trace_, "G %d %ld %08x %016" PRIx64 "\n", n_gen_, n_eval_, crc, dbits(hv));
    }
    ++n_gen_;
}

void GABase::opt_from_first_front() {
    opt_.clear();
    if (pop_.empty()) return;
    const auto fronts = pareto::fast_nds(static_cast<int>(pop_.size()), [&](int i) -> const Obj& { return pop_[i].F; });
    for (int i : fronts[0]) opt_.push_back(pop_[i]);
}
