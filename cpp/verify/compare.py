"""Compare the outputs of py_reference.py and build/pareto_nrpa for one run.

  python compare.py PREFIX_PY PREFIX_CPP
expects PREFIX.{dump,trace,pol} (and optionally .inst) for both sides.

Exit status 0 iff the results (instance data, every playout, hypervolume history,
final Pareto front, policy weights) are byte-identical. Internal policy values are
reported separately (they may differ in the last bits, see README).
"""
import filecmp
import os
import sys


def policy_diff(a, b):
    max_abs = max_rel = 0.0
    n = same = 0
    with open(a) as fa, open(b) as fb:
        for la, lb in zip(fa, fb):
            va, vb = float(la.split()[2]), float(lb.split()[2])
            n += 1
            same += va == vb
            d = abs(va - vb)
            max_abs = max(max_abs, d)
            if va != 0:
                max_rel = max(max_rel, d / abs(va))
    return n, same, max_abs, max_rel


def main():
    py, cc = sys.argv[1], sys.argv[2]
    ok = True
    report = []
    for ext in ("inst", "trace", "dump"):
        if os.path.exists(py + "." + ext) and os.path.exists(cc + "." + ext):
            same = filecmp.cmp(py + "." + ext, cc + "." + ext, shallow=False)
            ok &= same
            msg = "identical" if same else "DIFFERENT"
            if not same and ext == "trace":
                with open(py + "." + ext) as fa, open(cc + "." + ext) as fb:
                    la, lb = fa.read().splitlines(), fb.read().splitlines()
                first = next((i for i, (a, b) in enumerate(zip(la, lb)) if a != b), min(len(la), len(lb)))
                msg += "(first difference at line %d of %d/%d)" % (first + 1, len(la), len(lb))
            report.append("%s=%s" % (ext, msg))
    if os.path.exists(py + ".pol"):
        n, same, max_abs, max_rel = policy_diff(py + ".pol", cc + ".pol")
        report.append("policy_values: %d/%d bit-equal, max_abs_diff=%.3g max_rel_diff=%.3g" % (same, n, max_abs, max_rel))
    print(("OK   " if ok else "FAIL ") + os.path.basename(py) + "  " + "  ".join(report))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
