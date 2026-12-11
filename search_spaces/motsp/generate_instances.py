"""Generate the MOTSP benchmark instances: data/motsp/<n>_<i>.txt for n in {20, 50, 100}.

File format: first line n, then one line per city "x1 y1 x2 y2" (repr of the float, so the
values read back by Python and C++ are bit-identical). Coordinates are uniform in [0, 1).

    python search_spaces/motsp/generate_instances.py [--n-instances 10]
"""
import argparse
import json
import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "motsp")
SIZES = (20, 50, 100)
REF_POINTS = {"20": [20.0, 20.0], "50": [35.0, 35.0], "100": [65.0, 65.0]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-instances", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)
    for n in SIZES:
        for i in range(args.n_instances):
            rng = np.random.default_rng([0, n, i])  # stream 0: MOTSP
            coords = rng.random((n, 4))
            with open(os.path.join(DATA_DIR, f"{n}_{i}.txt"), "w") as f:
                f.write(f"{n}\n")
                for row in coords:
                    f.write(" ".join(repr(float(v)) for v in row) + "\n")
    with open(os.path.join(DATA_DIR, "nadirs.json"), "w") as f:
        json.dump(REF_POINTS, f, indent=4)
