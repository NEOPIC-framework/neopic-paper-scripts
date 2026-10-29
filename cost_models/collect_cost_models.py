#!/usr/bin/env python3
"""
Collect the results of submit_jobs_cost_models.py into one CSV.

Reads <BASE_DIR>/L<L>_dv<dv>_m<m>/N<Np>/inference.out and extracts
    - the mean time per step of the field evaluation (pic_plotter.py:
      "Average acceleration time per iteration: X millisec", first step excluded),
    - the split of the first steps into normalization / model / post-processing
      ("[it=k] norm:.. model:.. post:.. ms", if printed),
    - the number of model parameters ("Total number of model parameters: N").

Usage
    python collect_cost_models.py --base-dir <BASE_DIR> --out cost_models.csv
"""

import argparse
import csv
import glob
import os
import re

RX_TIME = re.compile(r"Average acceleration time per iteration:\s*([0-9.eE+-]+)\s*millisec")
RX_SPLIT = re.compile(r"\[it=(\d+)\]\s*norm:([0-9.]+)\s*model:([0-9.]+)\s*post:([0-9.]+)")
RX_PARAMS = re.compile(r"Total number of model parameters:\s*(\d+)")
RX_DIR = re.compile(r"L(\d+)_dv(\d+)_m(\d+)")


def parse(out_file):
    txt = open(out_file, errors="replace").read()
    t = RX_TIME.findall(txt)
    p = RX_PARAMS.findall(txt)
    split = RX_SPLIT.findall(txt)
    model_ms = [float(s[2]) for s in split if int(s[0]) > 0]   # skip it = 0 (warm-up)
    return (float(t[-1]) if t else None,
            int(p[-1]) if p else None,
            sum(model_ms) / len(model_ms) if model_ms else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--out", default="cost_models.csv")
    a = ap.parse_args()

    rows = []
    for out_file in sorted(glob.glob(os.path.join(a.base_dir, "L*_dv*_m*", "N*", "inference.out"))):
        arch = RX_DIR.search(out_file)
        n_p = int(os.path.basename(os.path.dirname(out_file))[1:])
        t, n_par, t_model = parse(out_file)
        L, dv, m = (int(x) for x in arch.groups())
        rows.append([L, dv, m, 2 * m, n_p, n_par, t, t_model])
        flag = "" if t is not None else "   <-- no timing found (job failed or still running?)"
        print(f"L={L} dv={dv:2d} m={m:2d} Np={n_p}: params={n_par}, time/step={t} ms, "
              f"model={t_model} ms{flag}")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n_layers", "dv", "m", "modes_per_dim", "n_particles", "n_params",
                    "time_per_step_ms", "model_time_ms_first_steps"])
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
