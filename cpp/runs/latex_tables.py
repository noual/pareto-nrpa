#!/usr/bin/env python3
"""LaTeX tables of the results: main-text tables (one per dataset, budgets as columns) and appendix tables (one per
metric, dataset and budget).

    python3 cpp/runs/latex_tables.py [--out run/results/cpp_runs_v4] [--no-ci] [--two-column]

Reads OUT/analysis/summary_budgets.csv (or summary.csv for single-budget runs), written by analyze.py, and
OUT/analysis/front_metrics_summary.csv, written by front_metrics.py. Writes into OUT/analysis/latex/:
    main_mo-tsptw.tex   panels (a) normalized hypervolume, (b) feasible-run rate
    main_mo-tsp.tex, main_mo-cvrp.tex   normalized hypervolume, panels (a) n = 20, (b) n = 50, (c) n = 100
                     Rows: the algorithms; columns: the budgets (10^4, 10^5, 10^6 evaluations). In each panel and
                     budget, best in bold and second best underlined.
    main_tables.tex  \\input of the three main tables
    hv_<dataset>_<budget>.tex, spread_<dataset>_<budget>.tex, spacing_<dataset>_<budget>.tex
    hv_per_instance_mo-tsptw_<budget>.tex   normalized hypervolume per MO-TSPTW instance (from
                     analysis/[budget_<B>/]per_instance.csv): one row per instance plus the mean over instances,
                     mean +- standard deviation over the 30 seeds; best of each row in bold, second underlined
    appendix_tables.tex  \\input of every appendix table, grouped by metric
    all_tables.tex   \\input of main_tables and appendix_tables

Appendix tables: rows are the algorithms, columns the instance sizes (one column for MO-TSPTW). Each cell is the mean over instances
of the mean over the 30 seeds, with its 95% hierarchical bootstrap CI in brackets (--no-ci to leave it out). In each
column the best value is in bold and the second best underlined; values equal at the printed precision share the
mark. The tables need \\usepackage{booktabs}.
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ALGOS = ["Pareto-NRPA", "Pareto-MCTS", "NSGA-II", "SMS-EMOA", "MOEA/D", "PLS"]
DATASETS = [("tsptw_moo", "MO-TSPTW", "mo-tsptw"), ("motsp", "MO-TSP", "mo-tsp"), ("mocvrp", "MO-CVRP", "mo-cvrp")]
SIZES = {"tsptw_moo": ["all"], "motsp": ["20", "50", "100"], "mocvrp": ["20", "50", "100"]}
DEFAULT_BUDGET = 100000
# metric key: (file stem, column prefix, higher is better, decimals, description for the caption)
METRICS = {
    "hv": ("nhv_mean", "nhv_ci", True, 3,
           "normalized hypervolume (1 = best front known on the instance; higher is better)"),
    "feasible": ("feasible_rate", "feasible_rate_ci", True, 1,
                 "percentage of runs whose final front contains a tour that respects every time window"),
    "spread": ("overall_spread", "overall_spread_ci", True, 3,
               "overall spread (extent of the front relative to the best known front, in [0, 1]; higher is better)"),
    "spacing": ("spacing", "spacing_ci", False, 4,
                "spacing (standard deviation of the nearest-neighbour distances on normalized objectives; "
                "lower is better; fronts of fewer than 2 points left out)"),
}


def fmt_budget(b):
    return f"{b:,}".replace(",", "{,}")


def budget_tag(b):
    return f"{b // 1000000}M" if b >= 1000000 and b % 1000000 == 0 else f"{b // 1000}k"


def marks(values, higher, decimals):
    """'best' / 'second' / '' per value, compared at the printed precision."""
    r = [None if np.isnan(v) else round(v, decimals) for v in values]
    distinct = sorted({v for v in r if v is not None}, reverse=higher)
    best = distinct[0] if distinct else None
    second = distinct[1] if len(distinct) > 1 else None
    return ["best" if v is not None and v == best else "second" if v is not None and v == second else "" for v in r]


def cell(v, lo, hi, mark, decimals, ci):
    if np.isnan(v):
        return "--"
    s = f"{v:.{decimals}f}"
    s = {"best": f"\\textbf{{{s}}}", "second": f"\\underline{{{s}}}", "": s}[mark]
    if ci and not np.isnan(lo):
        s += f" {{\\scriptsize [{lo:.{decimals}f}, {hi:.{decimals}f}]}}"
    return s


def table(df, metric, ss, label, tag, budget, n_inst, ci):
    col, ci_col, higher, dec, desc = METRICS[metric]
    sizes = SIZES[ss]
    heads = ["MO-TSPTW" if s == "all" else f"$n = {s}$" for s in sizes]
    cols = {}
    for s in sizes:
        d = df[df["size"].astype(str) == s].set_index("algorithm").reindex(ALGOS)
        v, lo, hi = d[col].values.astype(float), d[ci_col + "_low"].values.astype(float), \
            d[ci_col + "_high"].values.astype(float)
        m = marks(v, higher, dec)
        cols[s] = [cell(v[i], lo[i], hi[i], m[i], dec, ci) for i in range(len(ALGOS))]
    inst_txt = (f"{n_inst[sizes[0]]} instances" if len(sizes) == 1 else
                f"{n_inst[sizes[0]]} instances per size")
    caption = (f"{label}, {fmt_budget(budget)} evaluations per run: {desc}. Mean over {inst_txt} of the mean over "
               f"30 seeds" + (", with the 95\\% hierarchical bootstrap confidence interval in brackets" if ci else "") +
               ". Best in bold, second best underlined.")
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small",
             f"\\caption{{{caption}}}", f"\\label{{tab:{metric}-{tag}-{budget_tag(budget)}}}",
             "\\begin{tabular}{l" + "c" * len(sizes) + "}", "\\toprule",
             "Algorithm & " + " & ".join(heads) + " \\\\", "\\midrule"]
    for i, a in enumerate(ALGOS):
        lines.append(f"{a} & " + " & ".join(cols[s][i] for s in sizes) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def budget_head(b):
    e = int(round(np.log10(b)))
    return f"$10^{{{e}}}$" if 10 ** e == b else f"${fmt_budget(b)}$"


def main_table(panels, budgets, label, tag, caption, ci, env="table"):
    """panels: list of (title, df, metric); df rows for one dataset (and size), all budgets."""
    nb = len(budgets)
    lines = [f"\\begin{{{env}}}[htbp]", "\\centering", "\\small",
             f"\\caption{{{caption}}}", f"\\label{{tab:main-{tag}}}",
             "\\begin{tabular}{l" + "c" * nb + "}", "\\toprule",
             f" & \\multicolumn{{{nb}}}{{c}}{{Objective-function evaluations}} \\\\",
             f"\\cmidrule(l){{2-{nb + 1}}}",
             "Algorithm & " + " & ".join(budget_head(b) for b in budgets) + " \\\\"]
    for k, (title, df, metric) in enumerate(panels):
        col, ci_col, higher, dec, _ = METRICS[metric]
        lines += ["\\midrule", f"\\multicolumn{{{nb + 1}}}{{l}}{{\\textit{{({chr(97 + k)}) {title}}}}} \\\\"]
        cols = []
        for b in budgets:
            d = df[df.budget == b].set_index("algorithm").reindex(ALGOS)
            v, lo, hi = (d[c].values.astype(float) for c in (col, ci_col + "_low", ci_col + "_high"))
            m = marks(v, higher, dec)
            cols.append([cell(v[i], lo[i], hi[i], m[i], dec, ci) for i in range(len(ALGOS))])
        for i, a in enumerate(ALGOS):
            lines.append(f"{a} & " + " & ".join(c[i] for c in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}", ""]
    return "\n".join(lines)


def main_tables(hv, fm, budgets, ci, env="table"):
    """{file name: LaTeX} for the three main-text tables."""
    ci_txt = ", with the 95\\% hierarchical bootstrap confidence interval (instances, then seeds) in brackets" if ci else ""
    marks_txt = "In each panel and budget, the best value is in bold and the second best underlined."
    hv_txt = "normalized hypervolume (hypervolume divided by the best hypervolume found on the instance by any " \
             "algorithm at any budget; higher is better)"
    out = {}
    t = hv[hv.search_space == "tsptw_moo"]
    if not t.empty:
        n = int(t.n_instances.iloc[0])
        panels = [("Normalized hypervolume", t, "hv")]
        cap = (f"MO-TSPTW ({n} instances, 30 seeds per instance and algorithm). (a) {hv_txt[0].upper() + hv_txt[1:]}; "
               "runs without a feasible tour count as 0. ")
        if fm is not None and "feasible_rate" in fm:
            panels.append(("Feasible-run rate (\\%)", fm[fm.search_space == "tsptw_moo"], "feasible"))
            cap += ("(b) Percentage of runs whose final front contains at least one tour that respects every time "
                    "window. ")
        cap += f"Mean over instances of the mean over seeds{ci_txt}. {marks_txt}"
        out["main_mo-tsptw.tex"] = main_table(panels, budgets, "MO-TSPTW", "mo-tsptw", cap, ci, env)
    for ss, label, tag in DATASETS[1:]:
        t = hv[hv.search_space == ss]
        if t.empty:
            continue
        sizes = [s for s in SIZES[ss] if s in set(t["size"])]
        n = int(t.n_instances.iloc[0])
        panels = [(f"$n = {s}$", t[t["size"] == s], "hv") for s in sizes]
        cap = (f"{label}, {hv_txt}, by instance size $n$ ({n} instances per size, 30 seeds per instance and "
               f"algorithm). Mean over instances of the mean over seeds{ci_txt}. {marks_txt}")
        out[f"main_{tag}.tex"] = main_table(panels, budgets, label, tag, cap, ci, env)
    return out


def per_instance_table(p, budget, std):
    """Normalized HV per MO-TSPTW instance: rows = instances (+ mean), columns = algorithms."""
    dec = 3
    insts = sorted(p.instance.unique())
    M = p.pivot(index="instance", columns="algorithm", values="nhv_mean").reindex(index=insts, columns=ALGOS)
    S = p.pivot(index="instance", columns="algorithm", values="nhv_std").reindex(index=insts, columns=ALGOS)
    caption = (f"MO-TSPTW, {fmt_budget(budget)} evaluations per run: normalized hypervolume per instance "
               f"(1 = best front known on the instance; higher is better), mean"
               + (" $\\pm$ standard deviation" if std else "") +
               " over 30 seeds. Last row: mean over the instances. Best of each row in bold, second best underlined.")
    lines = ["\\begin{table*}[htbp]", "\\centering", "\\footnotesize",
             f"\\caption{{{caption}}}", f"\\label{{tab:hv-per-instance-mo-tsptw-{budget_tag(budget)}}}",
             "\\begin{tabular}{l" + "c" * len(ALGOS) + "}", "\\toprule",
             "Instance & " + " & ".join(ALGOS) + " \\\\", "\\midrule"]

    def row(name, v, sd):
        m = marks(v, True, dec)
        cells = []
        for i in range(len(ALGOS)):
            c = cell(v[i], np.nan, np.nan, m[i], dec, False)
            if std and sd is not None and not np.isnan(sd[i]):
                c += f" {{\\scriptsize $\\pm${sd[i]:.{dec}f}}}"
            cells.append(c)
        return f"{name} & " + " & ".join(cells) + " \\\\"

    for inst in insts:
        lines.append(row(inst.replace("_", "\\_"), M.loc[inst].values.astype(float), S.loc[inst].values.astype(float)))
    lines.append("\\midrule")
    lines.append(row("Mean", M.mean(axis=0).values.astype(float), None))
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO, "run", "results", "cpp_runs_v4"))
    ap.add_argument("--no-ci", action="store_true",
                    help="leave the confidence intervals (and the per-instance standard deviations) out")
    ap.add_argument("--two-column", action="store_true",
                    help="main tables as table* (full width): with the CIs they are about 12 cm wide, wider than a "
                         "column of a two-column paper")
    args = ap.parse_args()
    an = os.path.join(args.out, "analysis")
    dest = os.path.join(an, "latex")
    os.makedirs(dest, exist_ok=True)

    path = os.path.join(an, "summary_budgets.csv")
    hv = pd.read_csv(path if os.path.exists(path) else os.path.join(an, "summary.csv"))
    if "budget" not in hv:
        hv["budget"] = DEFAULT_BUDGET
    fm_path = os.path.join(an, "front_metrics_summary.csv")
    fm = pd.read_csv(fm_path) if os.path.exists(fm_path) else None
    if fm is None:
        print(f"{fm_path} not found (run front_metrics.py): only the hypervolume tables are written")
    for d in (hv, fm):
        if d is not None:
            d["size"] = d["size"].astype(str)

    budgets = sorted(int(b) for b in hv.budget.unique())
    mains = main_tables(hv, fm, budgets, not args.no_ci, "table*" if args.two_column else "table")
    for name, tex in mains.items():
        with open(os.path.join(dest, name), "w") as f:
            f.write(tex)
    with open(os.path.join(dest, "main_tables.tex"), "w") as f:
        f.write("% Generated by cpp/runs/latex_tables.py. Needs \\usepackage{booktabs}.\n")
        for name in mains:
            f.write(f"\\input{{{os.path.splitext(name)[0]}}}\n")

    written = {m: [] for m in METRICS if m != "feasible"}
    for metric in written:
        src = hv if metric == "hv" else fm
        if src is None:
            continue
        for b in sorted(src.budget.unique()):
            for ss, label, tag in DATASETS:
                df = src[(src.budget == b) & (src.search_space == ss)]
                if df.empty:
                    continue
                n_inst = df.groupby("size").n_instances.first().to_dict()
                name = f"{metric}_{tag}_{budget_tag(b)}.tex"
                with open(os.path.join(dest, name), "w") as f:
                    f.write(table(df, metric, ss, label, tag, int(b), n_inst, not args.no_ci))
                written[metric].append(name)

    # per-instance normalized HV on MO-TSPTW, one table per budget
    written["hv_per_instance"] = []
    for b in sorted(hv.budget.unique()):
        sub = os.path.join(an, f"budget_{b}", "per_instance.csv")
        path = sub if os.path.exists(sub) else os.path.join(an, "per_instance.csv")
        if not os.path.exists(path):
            continue
        p = pd.read_csv(path)
        p = p[p.search_space == "tsptw_moo"]
        if p.empty:
            continue
        name = f"hv_per_instance_mo-tsptw_{budget_tag(b)}.tex"
        with open(os.path.join(dest, name), "w") as f:
            f.write(per_instance_table(p, int(b), not args.no_ci))
        written["hv_per_instance"].append(name)

    with open(os.path.join(dest, "appendix_tables.tex"), "w") as f:
        f.write("% Generated by cpp/runs/latex_tables.py. Needs \\usepackage{booktabs}.\n")
        for metric, names in written.items():
            if names:
                f.write(f"\n% ---- {metric}\n")
                for name in names:
                    f.write(f"\\input{{{os.path.splitext(name)[0]}}}\n")
    with open(os.path.join(dest, "all_tables.tex"), "w") as f:
        f.write("% Generated by cpp/runs/latex_tables.py. Needs \\usepackage{booktabs}.\n"
                "\\input{main_tables}\n\\input{appendix_tables}\n")
    n = sum(len(v) for v in written.values())
    print(f"wrote {len(mains)} main tables (main_tables.tex) and {n} appendix tables (appendix_tables.tex) "
          f"into {dest}; all_tables.tex inputs both")


if __name__ == "__main__":
    main()
