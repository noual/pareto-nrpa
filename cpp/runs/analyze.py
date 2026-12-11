#!/usr/bin/env python3
"""Aggregate, test and plot the results of run_all.py.

    python3 cpp/runs/analyze.py [--out run/results/cpp_runs]

Writes into OUT/analysis/ (into OUT/analysis/budget_<B>/ for each budget when the runs have several):
    summary.csv        per group (dataset x size) and algorithm: normalized HV mean and 95% CI, gap to the best
                       algorithm of the group with 95% CI and Wilcoxon p-value, mean rank, share of instances where
                       the algorithm is best or statistically tied with the best, share of zero-HV runs, run time
    per_instance.csv   per instance and algorithm: mean / std / median of the raw and normalized HV, rank,
                       Holm-corrected Mann-Whitney p-value against the best algorithm of the instance, A12 effect size
    pairwise.csv       per group and ordered pair (A, B): number of instances where A is significantly better than B
    fig_final_hv.{png,pdf}, fig_anytime.{png,pdf}, fig_gap.{png,pdf}, fig_wins.{png,pdf},
    fig_per_instance.{png,pdf}, fig_pairwise.{png,pdf}
and, with several budgets, summary_budgets.csv, fig_budgets.{png,pdf}, fig_wins_budgets.{png,pdf}.
The same CSVs (restricted to the dataset) and figures (one panel per instance size: 1x1 for MO-TSPTW, 1x3 for
MO-TSP and MO-CVRP) are also written per dataset into OUT/analysis/<dataset>/[budget_<B>/].

Normalized HV: HV of a run divided by the best HV reached on the instance by any run of any algorithm
(1 = best known front). CIs: hierarchical bootstrap (instances resampled, then the 30 seeds of each algorithm
within each instance), 10,000 replicates, percentile intervals.
"""
import argparse
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from utils_moo import plot_helpers as ph  # noqa: E402  project visual identity

ph.configure("paper", rc={"pdf.fonttype": 42})  # embed TrueType fonts in the PDFs

ALGOS = ["Pareto-NRPA", "Pareto-MCTS", "NSGA-II", "SMS-EMOA", "MOEA/D", "PLS"]
# Pareto-NRPA wears the "ours" role color; the baselines take the project palette in order
COLORS = {"Pareto-NRPA": ph.color("ours"),
          **dict(zip(ALGOS[1:], [c for c in ph.PALETTE if c != ph.color("ours")]))}
MARKERS = dict(zip(ALGOS, ["o", "s", "^", "D", "v", "P"]))
LW, MS = ph.line_plot_params()["linewidth"], ph.line_plot_params()["markersize"]
W, H = ph.FIG_DOUBLE, ph.FIG_HEIGHT
GROUPS = [("tsptw_moo", "all", "MO-TSPTW"),
          ("motsp", "20", "MO-TSP 20"), ("motsp", "50", "MO-TSP 50"), ("motsp", "100", "MO-TSP 100"),
          ("mocvrp", "20", "MO-CVRP 20"), ("mocvrp", "50", "MO-CVRP 50"), ("mocvrp", "100", "MO-CVRP 100")]
LABELS = {"tsptw_moo": "MO-TSPTW", "motsp": "MO-TSP", "mocvrp": "MO-CVRP"}
DATASETS = [("tsptw_moo", "MO-TSPTW"), ("motsp", "MO-TSP"), ("mocvrp", "MO-CVRP")]
DEFAULT_BUDGET = 100000  # runs without a budget column used the binaries' defaults
TEXT, TEXT2 = "#333333", "#777777"
# sequential map for the "% of instances" heatmaps: one hue (the palette's blue-grey), light to dark
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#FFFFFF", "#B7C1D6", "#4F648F", "#26324A"])
B = 10000
ALPHA = 0.05


def heat_axes(ax):
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)


def suptitle(fig, text):
    size = plt.rcParams["axes.titlesize"]
    fig.suptitle(textwrap.fill(text, int(fig.get_figwidth() * 72 / (size * 0.5))), x=0.01, ha="left",
                 fontsize=size, color=TEXT)


def group_of(ss, inst):
    return (ss, "all" if ss == "tsptw_moo" else inst.split("_")[0])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def a12(x, y):
    """Vargha-Delaney A: probability that a run of x beats a run of y (ties count 1/2)."""
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    return float(((x > y) + 0.5 * (x == y)).mean())


def mwu(x, y):
    if np.all(x == x[0]) and np.all(y == y[0]) and x[0] == y[0]:
        return 1.0
    return float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)


NOTE = ""


def save(fig, out, name):
    fig.tight_layout()
    if NOTE:
        y = -0.005
        if fig.legends:  # legend placed under the panels: the note goes below it
            fig.canvas.draw()
            inv = fig.transFigure.inverted()
            y = min(inv.transform(lg.get_window_extent())[0, 1] for lg in fig.legends) - 0.01
        fig.text(0.01, y, textwrap.fill(NOTE, int(fig.get_figwidth() * 72 / (6 * 0.5))), fontsize=6,
                 color=TEXT2, ha="left", va="top")
    os.makedirs(out, exist_ok=True)
    ph.savefig(fig, os.path.join(out, f"{name}.png"), also_pdf=True)


def fmt_evals(x, _=None):
    if x == 0:
        return "0"
    return f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1000:.0f}k"


def analyze_budget(runs, hv, budget, out, rng):
    """Statistics and figures of the runs of one budget (runs.nhv / hv.nhv already normalized)."""
    os.makedirs(out, exist_ok=True)
    # ------------------------------------------------------------------ per instance
    rows = []
    for (ss, inst), d in runs.groupby(["search_space", "instance"]):
        vals = {a: d[d.algorithm == a].sort_values("seed") for a in ALGOS}
        means = {a: v.nhv.mean() for a, v in vals.items()}
        best_a = max(ALGOS, key=lambda a: means[a])
        others = [a for a in ALGOS if a != best_a]
        padj = dict(zip(others, holm([mwu(vals[best_a].nhv.values, vals[a].nhv.values) for a in others])))
        padj[best_a] = 1.0
        ranks = pd.Series(means).rank(ascending=False)
        for a in ALGOS:
            v = vals[a]
            rows.append({"search_space": ss, "size": group_of(ss, inst)[1], "instance": inst, "algorithm": a,
                         "n_runs": len(v), "hv_mean": v.final_hv.mean(), "hv_std": v.final_hv.std(),
                         "hv_median": v.final_hv.median(), "nhv_mean": v.nhv.mean(), "nhv_std": v.nhv.std(),
                         "rank": ranks[a], "best_algorithm": best_a, "p_vs_best_holm": padj[a],
                         "tied_with_best": padj[a] >= ALPHA,
                         "a12_vs_best": a12(v.nhv.values, vals[best_a].nhv.values),
                         "zero_hv_runs": int((v.final_hv <= 0).sum()), "wall_time_s": v.wall_time_s.mean()})
    per_inst = pd.DataFrame(rows)
    per_inst.to_csv(os.path.join(out, "per_instance.csv"), index=False)

    # ------------------------------------------------------------------ pairwise significance per instance
    pair_rows = []
    for (ss, size, label) in GROUPS:
        g = runs[(runs.search_space == ss) & (runs.group == (ss, size))]
        wins = {(a, b): 0 for a in ALGOS for b in ALGOS if a != b}
        n_inst = 0
        for inst, d in g.groupby("instance"):
            n_inst += 1
            v = {a: d[d.algorithm == a].nhv.values for a in ALGOS}
            pairs = [(a, b) for i, a in enumerate(ALGOS) for b in ALGOS[i + 1:]]
            padj = holm([mwu(v[a], v[b]) for a, b in pairs])
            for (a, b), p in zip(pairs, padj):
                if p < ALPHA:
                    if v[a].mean() > v[b].mean():
                        wins[(a, b)] += 1
                    else:
                        wins[(b, a)] += 1
        for (a, b), w in wins.items():
            pair_rows.append({"group": label, "algorithm_a": a, "algorithm_b": b, "n_instances": n_inst,
                              "a_significantly_better": w})
    pairwise = pd.DataFrame(pair_rows)
    pairwise.to_csv(os.path.join(out, "pairwise.csv"), index=False)

    # ------------------------------------------------------------------ group summary with bootstrap CIs
    summ = []
    boot_store = {}
    for (ss, size, label) in GROUPS:
        g = runs[(runs.search_space == ss) & (runs.group == (ss, size))]
        insts = sorted(g.instance.unique())
        n_seeds = g.groupby(["instance", "algorithm"]).size().min()
        X = np.stack([np.stack([g[(g.instance == i) & (g.algorithm == a)].sort_values("seed").nhv.values[:n_seeds]
                                for a in ALGOS]) for i in insts])  # (inst, algo, seed)
        n_i = len(insts)
        point = X.mean(axis=(0, 2))
        boot = np.empty((B, len(ALGOS)))
        for b0 in range(0, B, 500):
            nb = min(500, B - b0)
            ii = rng.integers(0, n_i, size=(nb, n_i))
            ss_idx = rng.integers(0, n_seeds, size=(nb, n_i, len(ALGOS), n_seeds))
            Xi = X[ii]  # (nb, n_i, algo, seed)
            boot[b0:b0 + nb] = np.take_along_axis(Xi, ss_idx, axis=3).mean(axis=(1, 3))
        boot_store[label] = boot
        best_a = int(np.argmax(point))
        inst_means = X.mean(axis=2)  # (inst, algo)
        pi = per_inst[(per_inst.search_space == ss) & (per_inst["size"] == size)]
        for k, a in enumerate(ALGOS):
            diff = boot[:, k] - boot[:, best_a]
            rel = boot[:, k] / boot[:, best_a] - 1
            if k == best_a:
                p_w = np.nan
            else:
                d = inst_means[:, k] - inst_means[:, best_a]
                p_w = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            pa = pi[pi.algorithm == a]
            summ.append({
                "group": label, "search_space": ss, "size": size, "algorithm": a, "n_instances": n_i,
                "n_runs": int(pa.n_runs.sum()),
                "nhv_mean": point[k], "nhv_ci_low": np.percentile(boot[:, k], 2.5),
                "nhv_ci_high": np.percentile(boot[:, k], 97.5),
                "best_algorithm": ALGOS[best_a],
                "gap_to_best": point[k] - point[best_a], "gap_ci_low": np.percentile(diff, 2.5),
                "gap_ci_high": np.percentile(diff, 97.5),
                "rel_gap_to_best_pct": 100 * (point[k] / point[best_a] - 1),
                "rel_gap_ci_low_pct": 100 * np.percentile(rel, 2.5), "rel_gap_ci_high_pct": 100 * np.percentile(rel, 97.5),
                "wilcoxon_p_vs_best": p_w,
                "mean_rank": pa["rank"].mean(),
                "pct_instances_best": 100 * (pa.best_algorithm == a).mean(),
                "pct_instances_best_or_tied": 100 * pa.tied_with_best.mean(),
                "pct_zero_hv_runs": 100 * pa.zero_hv_runs.sum() / pa.n_runs.sum(),
                "mean_wall_time_s": pa.wall_time_s.mean(),
            })
    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)

    # ------------------------------------------------------------------ anytime curves
    # mean and 95% band (bootstrap over instances, then seeds) per group and algorithm, on a common grid
    grid = np.linspace(0, budget, 201)
    curves = {}
    for (ss, inst, algo), d in hv.groupby(["search_space", "instance", "algorithm"], observed=True):
        mats = []
        for _, r in d.groupby("seed"):
            e, v = r.evaluations.values, r.nhv.values
            idx = np.searchsorted(e, grid, side="right") - 1
            # before the first record: no value; after the last one (early stop): last value carried forward
            mats.append(np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan))
        curves[(ss, inst, algo)] = np.vstack(mats)
    del hv
    anytime = {}
    for (ss, size, label) in GROUPS:
        insts = sorted({k[1] for k in curves if k[0] == ss and group_of(ss, k[1]) == (ss, size)})
        for a in ALGOS:
            C = np.stack([curves[(ss, i, a)] for i in insts])  # (inst, seed, grid)
            complete = ~np.isnan(C).any(axis=(0, 1))  # plot only where every run has recorded a value
            mean = np.where(complete, np.nanmean(C, axis=(0, 1)), np.nan)
            nb = 1000
            ii = rng.integers(0, len(insts), size=(nb, len(insts)))
            si = rng.integers(0, C.shape[1], size=(nb, len(insts), C.shape[1]))
            bm = np.empty((nb, len(grid)))
            for b in range(nb):
                bm[b] = np.nanmean(C[ii[b][:, None], si[b]], axis=(0, 1))
            lo, hi = np.nanpercentile(bm, [2.5, 97.5], axis=0)
            anytime[(label, a)] = (mean, np.where(complete, lo, np.nan), np.where(complete, hi, np.nan))
    del curves

    pd.set_option("display.width", 200)
    print(f"\n=== budget {budget:,} ===")
    cols = ["group", "algorithm", "nhv_mean", "nhv_ci_low", "nhv_ci_high", "rel_gap_to_best_pct",
            "rel_gap_ci_low_pct", "rel_gap_ci_high_pct", "wilcoxon_p_vs_best", "mean_rank",
            "pct_instances_best_or_tied", "pct_zero_hv_runs", "mean_wall_time_s"]
    print(summary[cols].round(4).to_string(index=False))
    return dict(summary=summary, per_inst=per_inst, pairwise=pairwise, anytime=anytime, grid=grid, budget=budget)


# ====================================================================== figures
# Every figure takes the list of groups to show: all of GROUPS gives the 2x4 overview (legend in the free 8th
# panel), the groups of one dataset give one row of panels (1x1 for MO-TSPTW, 1x3 for MO-TSP and MO-CVRP) with
# the legend under the panels.

def legend_handles(markers=True):
    return [Line2D([0], [0], color=COLORS[a], marker=MARKERS[a] if markers else None, lw=LW, ms=MS, label=a)
            for a in ALGOS]


def panels(groups, row_height, sharey=False, width=None):
    if len(groups) == len(GROUPS):
        fig, axes = ph.make_fig(ncols=4, nrows=2, width=W, height=2 * row_height, sharey=sharey)
        axes = axes.ravel()
        axes[-1].axis("off")
        return fig, axes[:len(groups)], axes[-1]
    n = len(groups)
    fig, axes = ph.make_fig(ncols=n, nrows=1, width=width or (W if n > 1 else ph.FIG_SINGLE), height=row_height,
                            sharey=sharey)
    return fig, np.atleast_1d(axes), None


def add_legend(fig, legend_ax, handles):
    if legend_ax is not None:
        legend_ax.legend(handles=handles, loc="center", title="algorithm")
    else:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False,
                   ncol=6 if fig.get_figwidth() > 5 else 3)


def first_col(ax):
    return ax.get_subplotspec().is_first_col()


def fig_intervals(summary, groups, cols, ref, xlabel, title, out, name, xlim=None, panel_title=None):
    """One panel per group: mean (marker) and 95% CI (bar) per algorithm, algorithms on the y axis."""
    fig, axes, _ = panels(groups, 1.15 * H, sharey=True)
    for ax, (ss, size, label) in zip(axes, groups):
        s = summary[summary.group == label].set_index("algorithm")
        for y, a in enumerate(ALGOS):
            m, lo, hi = s.loc[a, cols]
            ax.plot([lo, hi], [y, y], color=COLORS[a], lw=LW + 0.5, solid_capstyle="round")
            ax.plot(m, y, marker=MARKERS[a], color=COLORS[a], ms=MS + 1, mec="white", mew=0.8, ls="none")
        ax.axvline(ref(s), color=TEXT2, lw=0.8, ls=":")
        ax.set_title(panel_title(s, label) if panel_title else label)
        ax.set_yticks(range(len(ALGOS)), ALGOS)
        ax.set_ylim(len(ALGOS) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
        if xlim:
            ax.set_xlim(*xlim(s))
        ax.set_xlabel(xlabel)
    suptitle(fig, title)
    save(fig, out, name)


def fig_anytime(st, groups, out):
    grid, budget = st["grid"], st["budget"]
    fig, axes, legend_ax = panels(groups, 1.2 * H)
    for ax, (ss, size, label) in zip(axes, groups):
        for a in ALGOS:
            mean, lo, hi = st["anytime"][(label, a)]
            ax.fill_between(grid, lo, hi, color=COLORS[a], alpha=0.18, lw=0)
            ax.plot(grid, mean, color=COLORS[a], lw=LW)
        ax.set_title(label)
        ax.set_xlim(0, budget)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt_evals))
        ax.set_xlabel("evaluations")
        if first_col(ax):
            ax.set_ylabel("normalized HV")
        ymin = max(0.0, np.nanmin([np.nanmin(ln.get_ydata()[40:]) for ln in ax.get_lines()]) - 0.05)
        ax.set_ylim(ymin, 1.0)
    add_legend(fig, legend_ax, legend_handles(markers=False))
    suptitle(fig, "Anytime normalized hypervolume (mean, 95% bootstrap band)")
    save(fig, out, "fig_anytime")


def fig_wins(summary, groups, out):
    """Share of instances where each algorithm is best or statistically tied with the best (one budget)."""
    M = summary.pivot(index="algorithm", columns="group", values="pct_instances_best_or_tied").loc[
        ALGOS, [g[2] for g in groups]]
    wide = len(groups) > 3
    fig, ax = ph.make_fig(width=W if wide else ph.FIG_SINGLE, height=1.15 * H)
    im = ax.imshow(M.values, cmap=CMAP, vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=7, color="white" if v > 55 else TEXT)
    ax.set_xticks(range(M.shape[1]), M.columns)
    ax.set_yticks(range(M.shape[0]), M.index)
    heat_axes(ax)
    ax.set_title("Instances where the algorithm is best or not significantly worse than the best "
                 "(Mann-Whitney over 30 seeds, Holm-corrected, α = 0.05)" if wide else
                 "Best or tied with the best (% of instances; Mann-Whitney, Holm, α = 0.05)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.03 if wide else 0.06, pad=0.02,
                 label="% of instances").outline.set_visible(False)
    save(fig, out, "fig_wins")


def instance_order(insts, ss):
    return sorted(insts, key=lambda s: (int(s.split("_")[0]), s) if ss != "tsptw_moo" else s)


def per_instance_errorbars(ax, p, order):
    x = np.arange(len(order))
    w = 0.8 / len(ALGOS)
    for k, a in enumerate(ALGOS):
        q = p[p.algorithm == a].set_index("instance").loc[order]
        half = stats.t.ppf(0.975, q.n_runs - 1) * q.nhv_std / np.sqrt(q.n_runs)
        ax.errorbar(x + (k - 2.5) * w, q.nhv_mean, yerr=half, fmt=MARKERS[a], color=COLORS[a], ms=3,
                    elinewidth=0.7, capsize=0, label=a)
    ax.set_xticks(x, order, rotation=60, ha="right", rotation_mode="anchor", fontsize=6)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="x", visible=False)


def fig_per_instance(per_inst, groups, out):
    title = "Per-instance final normalized HV (mean over 30 seeds, 95% CI of the mean)"
    if len(groups) == len(GROUPS):  # overview: one row per dataset
        fig, axes = ph.make_fig(nrows=3, width=W, height=3.1 * H)
        for ax, (ss, label) in zip(axes, DATASETS):
            p = per_inst[per_inst.search_space == ss]
            per_instance_errorbars(ax, p, instance_order(p.instance.unique(), ss))
            ax.set_ylabel("normalized HV")
            ax.set_title(label, loc="left")
        axes[0].legend(handles=legend_handles(), ncol=6, loc="lower left", bbox_to_anchor=(0, 1.12), frameon=False)
    else:  # one dataset: one panel per instance size, full width
        fig, axes, _ = panels(groups, 1.25 * H, sharey=True, width=W)
        for ax, (ss, size, label) in zip(axes, groups):
            p = per_inst[(per_inst.search_space == ss) & (per_inst["size"] == size)]
            per_instance_errorbars(ax, p, instance_order(p.instance.unique(), ss))
            ax.set_title(label)
            if first_col(ax):
                ax.set_ylabel("normalized HV")
        add_legend(fig, None, legend_handles())
    suptitle(fig, title)
    save(fig, out, "fig_per_instance")


def fig_pairwise(pairwise, groups, out):
    pw = pairwise[pairwise.group.isin([g[2] for g in groups])]
    P = pw.groupby(["algorithm_a", "algorithm_b"]).a_significantly_better.sum().unstack().reindex(
        index=ALGOS, columns=ALGOS)
    n_total = pw.drop_duplicates("group").n_instances.sum()
    fig, ax = ph.make_fig(width=1.3 * ph.FIG_SINGLE, height=1.45 * H)
    vals = P.values.astype(float)
    im = ax.imshow(np.where(np.isnan(vals), np.nan, vals / n_total * 100), vmin=0, vmax=100, aspect="auto",
                   cmap=CMAP)
    for i in range(len(ALGOS)):
        for j in range(len(ALGOS)):
            if i != j:
                v = vals[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v / n_total > 0.55 else TEXT)
    ax.set_xticks(range(len(ALGOS)), ALGOS, rotation=30, ha="right")
    ax.set_yticks(range(len(ALGOS)), ALGOS)
    heat_axes(ax)
    ax.set_xlabel("... significantly better than (column)")
    ax.set_ylabel("row algorithm ...")
    ax.set_title(f"Instances (out of {n_total}) where row is significantly better than column "
                 "(Mann-Whitney, Holm-corrected per instance, α = 0.05)", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, label="% of instances").outline.set_visible(False)
    save(fig, out, "fig_pairwise")


def budget_figures(st, groups, out):
    """CSVs (restricted to the groups) and figures of one budget."""
    os.makedirs(out, exist_ok=True)
    labels = [g[2] for g in groups]
    summary = st["summary"]
    if len(groups) < len(GROUPS):
        sss = {g[0] for g in groups}
        summary[summary.group.isin(labels)].to_csv(os.path.join(out, "summary.csv"), index=False)
        st["per_inst"][st["per_inst"].search_space.isin(sss)].to_csv(os.path.join(out, "per_instance.csv"),
                                                                     index=False)
        st["pairwise"][st["pairwise"].group.isin(labels)].to_csv(os.path.join(out, "pairwise.csv"), index=False)
    fig_intervals(summary, groups, ["nhv_mean", "nhv_ci_low", "nhv_ci_high"], lambda s: s.nhv_mean.max(),
                  "normalized HV",
                  "Final normalized hypervolume (mean over instances and seeds, 95% bootstrap CI; 1 = best known)",
                  out, "fig_final_hv", xlim=lambda s: (max(0, s.nhv_ci_low.min() - 0.05), 1.0))
    fig_intervals(summary, groups, ["rel_gap_to_best_pct", "rel_gap_ci_low_pct", "rel_gap_ci_high_pct"],
                  lambda s: 0, "HV gap to best (%)",
                  "Relative hypervolume gap to the best algorithm of each group (the one at 0; 95% bootstrap CI)",
                  out, "fig_gap")
    fig_anytime(st, groups, out)
    fig_wins(summary, groups, out)
    fig_per_instance(st["per_inst"], groups, out)
    fig_pairwise(st["pairwise"], groups, out)


def cross_budget(summary, budgets, groups, out):
    """Normalized HV against the budget, and winners per budget."""
    os.makedirs(out, exist_ok=True)
    labels = [g[2] for g in groups]
    summary = summary[summary.group.isin(labels)]
    summary.to_csv(os.path.join(out, "summary_budgets.csv"), index=False)
    fig, axes, legend_ax = panels(groups, 1.2 * H)
    for ax, (ss, size, label) in zip(axes, groups):
        s = summary[summary.group == label]
        for a in ALGOS:
            q = s[s.algorithm == a].sort_values("budget")
            ax.fill_between(q.budget, q.nhv_ci_low, q.nhv_ci_high, color=COLORS[a], alpha=0.15, lw=0)
            ax.plot(q.budget, q.nhv_mean, color=COLORS[a], lw=LW, marker=MARKERS[a], ms=MS, mec="white", mew=0.6)
        ax.set_xscale("log")
        ax.set_xticks(budgets, [fmt_evals(b) for b in budgets])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(label)
        ax.set_xlabel("budget (evaluations)")
        if first_col(ax):
            ax.set_ylabel("normalized HV")
        ax.set_ylim(max(0.0, s.nhv_ci_low.min() - 0.05), 1.0)
    add_legend(fig, legend_ax, legend_handles())
    suptitle(fig, "Final normalized hypervolume against the budget (mean, 95% bootstrap CI; "
                  "1 = best known over all budgets)")
    save(fig, out, "fig_budgets")

    # best-or-tied share, groups x budgets
    cols = [(label, b) for label in labels for b in budgets]
    M = np.array([[summary[(summary.group == g) & (summary.budget == b) & (summary.algorithm == a)]
                   .pct_instances_best_or_tied.iloc[0] for (g, b) in cols] for a in ALGOS])
    several = len(groups) > 1
    fig, ax = ph.make_fig(width=W if several else ph.FIG_SINGLE, height=1.3 * H if several else 1.2 * H)
    im = ax.imshow(M, cmap=CMAP, vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6 if several else 7,
                    color="white" if M[i, j] > 55 else TEXT)
    ax.set_xticks(range(len(cols)), [fmt_evals(b) for _, b in cols], fontsize=6 if several else 7)
    if several:
        for k, label in enumerate(labels):
            ax.text(k * len(budgets) + (len(budgets) - 1) / 2, -0.6, label, ha="center", va="bottom", fontsize=7,
                    color=TEXT)
            if k:
                ax.axvline(k * len(budgets) - 0.5, color="white", lw=2.5)
    else:
        ax.set_xlabel("budget (evaluations)")
    ax.set_yticks(range(len(ALGOS)), ALGOS)
    heat_axes(ax)
    ax.set_title("% of instances where the algorithm is best or not significantly worse than the best, per "
                 "budget (Mann-Whitney over 30 seeds, Holm-corrected, α = 0.05)" if several else
                 f"{labels[0]}: best or tied with the best (% of instances; Mann-Whitney, Holm, α = 0.05)",
                 loc="left", pad=24 if several else 6)
    fig.colorbar(im, ax=ax, fraction=0.02 if several else 0.06, pad=0.01 if several else 0.03,
                 label="% of instances").outline.set_visible(False)
    save(fig, out, "fig_wins_budgets")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO, "run", "results", "cpp_runs"))
    args = ap.parse_args()
    out = os.path.join(args.out, "analysis")
    os.makedirs(out, exist_ok=True)
    note_base = f"Runs: {os.path.basename(os.path.normpath(args.out))}"
    launches = os.path.join(args.out, "launches.jsonl")
    if os.path.exists(launches):
        import json
        with open(launches) as f:
            last = [json.loads(l) for l in f if l.strip()][-1]
        # launches.jsonl got its ga_mutation key in the same change as the Pareto-MCTS playout-bias fix
        mut = last.get("ga_mutation", "inversion")
        if isinstance(mut, dict):
            mut = "inversion" if set(mut.values()) == {"inversion"} else ", ".join(
                f"{LABELS.get(k, k)} {v}" for k, v in mut.items())
        note_base += (f" - NSGA-II / SMS-EMOA / MOEA/D mutation: {mut}; Pareto-MCTS playout bias: "
                      f"{'b[current city, next]' if 'ga_mutation' in last else 'b[last tree move, next] (pre-fix)'}")
        if "mocvrp_baseline_encoding" in last:
            note_base += "; MO-CVRP baselines: giant tour + n-1 route separators"
        elif "mocvrp" in str(last.get("search_spaces", "")):
            note_base += "; MO-CVRP baselines: greedy split (no route separators)"
    note_base += "; Pareto-MCTS evaluations = playouts"
    rng = np.random.default_rng(12345)

    runs = pd.read_csv(os.path.join(args.out, "runs.csv"))
    runs = runs[runs.status == "ok"].copy()
    runs["budget"] = runs["budget"].fillna(DEFAULT_BUDGET).astype(int) if "budget" in runs else DEFAULT_BUDGET
    runs["group"] = [group_of(s, i) for s, i in zip(runs.search_space, runs.instance)]
    # best known: over every run of every algorithm and budget on the instance
    best = runs.groupby(["search_space", "instance"]).final_hv.max().rename("best_hv")
    runs = runs.join(best, on=["search_space", "instance"])
    dropped = runs[runs.best_hv <= 0].instance.unique()
    runs = runs[runs.best_hv > 0].copy()
    runs["nhv"] = runs.final_hv / runs.best_hv
    if len(dropped):
        print("instances without any positive HV (left out):", list(dropped))

    # ------------------------------------------------------------------ anytime records, normalized the same way
    hv = pd.read_csv(os.path.join(args.out, "hypervolume.csv"),
                     dtype={"search_space": "category", "instance": "category", "algorithm": "category"},
                     usecols=lambda c: c in ("search_space", "instance", "algorithm", "budget", "seed", "evaluations",
                                             "hypervolume"))
    hv["budget"] = hv["budget"].fillna(DEFAULT_BUDGET).astype(int) if "budget" in hv else DEFAULT_BUDGET
    hv = hv.join(best, on=["search_space", "instance"])
    hv = hv[hv.best_hv > 0]
    hv["nhv"] = hv.hypervolume / hv.best_hv

    budgets = sorted(runs.budget.unique())
    several = len(budgets) > 1
    summaries = []
    for b in budgets:
        sub = f"budget_{b}" if several else ""
        globals()["NOTE"] = note_base + f"; budget {fmt_evals(b)} evaluations per run"
        st = analyze_budget(runs[runs.budget == b].copy(), hv[hv.budget == b], b, os.path.join(out, sub), rng)
        budget_figures(st, GROUPS, os.path.join(out, sub))
        for ss, name in DATASETS:
            budget_figures(st, [g for g in GROUPS if g[0] == ss], os.path.join(out, name, sub))
        print(f"wrote {os.path.join(out, sub)} and the per-dataset folders")
        sm = st["summary"]
        sm.insert(0, "budget", b)
        summaries.append(sm)
    if several:
        globals()["NOTE"] = note_base
        allsum = pd.concat(summaries)
        cross_budget(allsum, budgets, GROUPS, out)
        for ss, name in DATASETS:
            cross_budget(allsum, budgets, [g for g in GROUPS if g[0] == ss], os.path.join(out, name))


if __name__ == "__main__":
    main()
