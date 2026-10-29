#!/usr/bin/env python3
"""
In-loop (ML-in-the-loop) error analysis for the 2D-2V multi-app NEOPIC model.

One model, trained on several mini-apps with different teachers, advances the
particles itself. Each run is compared particle by particle with the run of its
own reference method (PIF, PIC or Barnes-Hut) from the same initial particles.

The error measures are those of the Landau damping study (neopic_error_tools.py):

    E-field  : sum_p |E - E_ref| / max_t sum_p |E_ref|      (--e-norm fixed, default)
    velocity : sum_p |v - v_ref| / sum_p |v_ref|
    position : mean distance per coordinate / L, with the periodic
               (minimum-image) distance for periodic cases and the plain
               distance for open boundaries (cyclotron, see OPEN_BOUNDARY)

Usage
    python ml_in_the_loop_analysis_different_mini_apps.py all          # compute + plot
    python ml_in_the_loop_analysis_different_mini_apps.py compute      # only raw sums
    python ml_in_the_loop_analysis_different_mini_apps.py plot         # only figures
    python ml_in_the_loop_analysis_different_mini_apps.py all --cases tsi bti

Raw results : <out>/raw/<case>.npz   (per-step sums, as in in_loop.py)
Figures/CSV : <out>/
"""

import argparse
import csv
import os

import numpy as np

import neopic_error_tools as T

# ============================================================
# Configuration (edit here) -- PLEASE CHECK THE PATHS
# ============================================================
BASE_DIR = "./model_evaluations"            # can be overridden with --base-dir
OUT_DIR = "ml_in_loop_analysis/Np_1million"
N_PART = 1_000_000                           # can be overridden with --n

# {base}, {case}, {ref}, {n}
MODEL_FILE = "{base}/{case}/Inference_{n}_{case}.h5"
REF_FILE = "{base}/{case}/Reference_{ref}_{n}_{case}.h5"
MODEL_KEYS = ("Eout", "pos", "vel")
REF_KEYS = ("Eout_{ref}", "pos_{ref}", "vel_{ref}")

# case directory, reference method, domain length L (= 2 pi / k for the
# periodic cases), optional time window in steps (None = full run). For the
# instabilities, a window ending at saturation keeps the nonlinear phase out of
# the time average; the time histories always show the full run.
CASES = [
    ("weakLandau", "pif", 2.0 * np.pi / 0.5, None),
    ("strongLandau", "pif", 2.0 * np.pi / 0.5, None),
    ("tsi", "pic", 2.0 * np.pi / 0.5, None),
    ("bti", "pic", 2.0 * np.pi / 0.21, None),
    ("cyclotron", "bh", 1.0, None),
]
# Mini-apps with open boundary conditions: the position error uses the plain
# distance |x - x_ref| instead of the periodic one (L is then only a length scale)
OPEN_BOUNDARY = {"cyclotron"}
# Training horizon (steps) and time step of each mini-app. All mini-apps were
# trained on 600 steps; inference runs to twice the training horizon.
TRAIN_STEPS = 600
DT_CASE = {"weakLandau": 0.05, "strongLandau": 0.05, "tsi": 0.05, "bti": 0.05,
           "cyclotron": 0.01}
# Time axis of the histories: "normalized" (t / T_train, end of training at 1
# for every mini-app), "physical" (t omega_p) or "steps"
TIME_AXIS = "normalized"

CASE_LABELS = {"weakLandau": "Weak Landau", "strongLandau": "Strong Landau",
               "tsi": "Two-stream", "bti": "Bump-on-tail", "cyclotron": "Cyclotron"}
# Colours identify the reference method, as in the other figures of the paper
# (PIC blue, PIF orange, Barnes-Hut grey); line styles separate the mini-apps
# that share a reference method.
METHOD_COLORS = {"pic": "tab:blue", "pif": "tab:orange", "bh": "tab:gray"}
METHOD_NAMES = {"pic": "PIC", "pif": "PIF", "bh": "Barnes-Hut"}
CASE_STYLES = {"weakLandau": "-", "strongLandau": "--", "tsi": "-", "bti": "--",
               "cyclotron": "-"}
SHOW_MEDIAN = False  # also mark the time median on the bar chart


# ============================================================
# Computing raw per-step sums
# ============================================================
def compute_record(model_file, ref_file, ref, L, periodic=True, desc=""):
    import h5py
    from tqdm import tqdm

    ref_keys = [k.format(ref=ref) for k in REF_KEYS]
    with h5py.File(model_file, "r") as fm, h5py.File(ref_file, "r") as fr:
        Em, Pm, Vm = (fm[k] for k in MODEL_KEYS)
        Er, Pr, Vr = (fr[k] for k in ref_keys)
        nt = min(Em.shape[0], Er.shape[0])
        if Em.shape[0] != Er.shape[0]:
            print(f"  WARNING: {Em.shape[0]} vs {Er.shape[0]} time steps, using {nt}")
        n = T.particles_first(Pr[0]).shape[0]
        rec = {k: [] for k in ("E_num", "E_ref", "v_num", "v_ref", "x_num")}
        for t in tqdm(range(nt), desc=desc, leave=False):
            a, b = T.l1_sums(Em[t], Er[t])
            rec["E_num"].append(a), rec["E_ref"].append(b)
            a, b = T.l1_sums(Vm[t], Vr[t])
            rec["v_num"].append(a), rec["v_ref"].append(b)
            if periodic:
                rec["x_num"].append(T.periodic_l1_sum(Pm[t], Pr[t], L))
            else:
                rec["x_num"].append(T.l1_sums(Pm[t], Pr[t])[0])
    rec = {k: np.asarray(v) for k, v in rec.items()}
    rec.update(N=n, L=L, periodic=periodic)
    return rec


def raw(out, case):
    return os.path.join(out, "raw", f"{case}.npz")


def compute(cases, base, out, n, overwrite):
    for case, ref, L, _ in cases:
        rf = raw(out, case)
        if os.path.exists(rf) and not overwrite:
            print(f"  {case}: raw sums exist, skipping (use --overwrite)")
            continue
        mf = MODEL_FILE.format(base=base, case=case, ref=ref, n=n)
        reff = REF_FILE.format(base=base, case=case, ref=ref, n=n)
        missing = [f for f in (mf, reff) if not os.path.exists(f)]
        if missing:
            print(f"  {case}: missing {missing}, skipping")
            continue
        print(f"  {case}: {mf}\n    vs {reff}")
        rec = compute_record(mf, reff, ref, L, periodic=case not in OPEN_BOUNDARY, desc=case)
        os.makedirs(os.path.dirname(rf), exist_ok=True)
        np.savez(rf, **rec, model_file=mf, ref_file=reff, ref=ref)


def load(raw_file):
    return dict(np.load(raw_file)) if os.path.exists(raw_file) else None


# ============================================================
# Plotting
# ============================================================
# position axis label: d is the periodic distance, except for OPEN_BOUNDARY cases
X_LABEL = r"$\langle d(x,x_{\rm ref})\rangle_p\,/\,L$"


def _ylabel(q, e_norm):
    return X_LABEL if q == "x" else T.ylabel_for(q, e_norm)


def _label(case, ref):
    return f"{CASE_LABELS.get(case, case)} ({METHOD_NAMES.get(ref, ref)})"


def _time_axis(case, n):
    """Time values of n steps and the end of the training horizon on that axis."""
    steps = np.arange(n)
    if TIME_AXIS == "normalized":
        return steps / TRAIN_STEPS, 1.0
    if TIME_AXIS == "physical":
        dt = DT_CASE.get(case, 1.0)
        return steps * dt, TRAIN_STEPS * dt
    return steps, TRAIN_STEPS


TIME_LABELS = {"normalized": r"$t\,/\,T_{\rm train}$", "physical": r"$t\,\omega_p$",
               "steps": "Time step"}


def plot_time_histories(recs, fname, e_norm):
    """E, x and v errors versus time, one line per mini-app; the dotted line
    marks the end of the training horizon."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    t_ends = set()
    for case, (rec, ref, _) in recs.items():
        for ax, q in zip(axes, ("E", "x", "v")):
            y = T.error_series(rec, q, e_norm)
            t, t_end = _time_axis(case, len(y))
            t_ends.add(t_end)
            ax.semilogy(t, y, color=METHOD_COLORS.get(ref), linestyle=CASE_STYLES.get(case, "-"),
                        label=_label(case, ref))
    for ax, q in zip(axes, ("E", "x", "v")):
        for t_end in sorted(t_ends):
            ax.axvline(t_end, color="0.5", linestyle=":", linewidth=1.5)
        ax.set_xlabel(TIME_LABELS[TIME_AXIS])
        ax.set_ylabel(_ylabel(q, e_norm), fontsize=12)
        ax.grid(True, which="both", alpha=0.3)
    axes[1].legend(title="Mini-app (reference)", loc="lower right")
    axes[-1].text(0.98, 0.03, "dotted: end of training horizon", transform=axes[-1].transAxes,
                  ha="right", va="bottom", fontsize=11, color="0.3")
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"  saved {fname}")


def plot_bars(recs, summary, fname, e_norm):
    """Time-averaged errors per mini-app, coloured by the reference method, over
    the training horizon (plain) and the extrapolation interval (hatched)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cases = list(recs)
    labels = [CASE_LABELS.get(c, c) for c in cases]
    colors = [METHOD_COLORS.get(recs[c][1], "tab:purple") for c in cases]
    x = np.arange(len(cases))
    w = 0.38
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, q in zip(axes, ("E", "x", "v")):
        for off, win, hatch in ((-w / 2, "train", None), (w / 2, "extrapolation", "///")):
            vals = [summary[q][c][win][0] for c in cases]
            ax.bar(x + off, vals, width=w, color=colors, edgecolor="k", linewidth=0.6,
                   hatch=hatch)
            if SHOW_MEDIAN:
                ax.plot(x + off, [summary[q][c][win][1] for c in cases], "D", color="k",
                        markersize=5, label="Median over time")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_yscale("log")
        ax.set_ylabel("Time-averaged " + _ylabel(q, e_norm), fontsize=12)
        ax.grid(True, axis="y", which="both", alpha=0.3)
    used = []
    for c in cases:
        if recs[c][1] not in used:
            used.append(recs[c][1])
    handles = [Patch(facecolor=METHOD_COLORS.get(m), edgecolor="k", label=METHOD_NAMES.get(m, m))
               for m in used]
    handles += [Patch(facecolor="white", edgecolor="k", label=r"$t\leq T_{\rm train}$"),
                Patch(facecolor="white", edgecolor="k", hatch="///",
                      label=r"$T_{\rm train}<t\leq 2T_{\rm train}$")]
    if SHOW_MEDIAN:
        handles += axes[0].get_legend_handles_labels()[0][:1]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(fname, dpi=300)
    plt.close(fig)
    print(f"  saved {fname}")


def plot(cases, out, e_norm):
    recs = {}
    for case, ref, _, tmax in cases:
        rec = load(raw(out, case))
        if rec is None:
            print(f"  {case}: no raw sums, skipping")
            continue
        recs[case] = (rec, ref, tmax)
    if not recs:
        return
    os.makedirs(out, exist_ok=True)
    summary = {q: {} for q in ("E", "x", "v")}
    rows = []
    for case, (rec, ref, tmax) in recs.items():
        for q in summary:
            y = T.time_window(T.error_series(rec, q, e_norm), tmax)
            windows = {"train": y[:TRAIN_STEPS], "extrapolation": y[TRAIN_STEPS:], "all": y}
            summary[q][case] = {}
            for win, yw in windows.items():
                m, md = T.summarize(yw) if yw.size else (np.nan, np.nan)
                summary[q][case][win] = (m, md)
                rows.append([q, case, ref, win, tmax, m, md])
    with open(os.path.join(out, f"error_summary_{e_norm}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "case", "reference", "window", "t_max_steps", "mean", "median"])
        w.writerows(rows)
    plot_time_histories(recs, os.path.join(out, f"time_history_{e_norm}.png"), e_norm)
    plot_bars(recs, summary, os.path.join(out, f"bars_{e_norm}.png"), e_norm)


# ============================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["compute", "plot", "all"])
    ap.add_argument("--cases", nargs="+", default=None,
                    help="subset of mini-apps (default: all in CASES)")
    ap.add_argument("--base-dir", default=BASE_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--n", type=int, default=N_PART, help="number of particles")
    ap.add_argument("--e-norm", default="fixed", choices=["fixed", "relative", "absolute"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    cases = [c for c in CASES if a.cases is None or c[0] in a.cases]
    if a.stage in ("compute", "all"):
        compute(cases, a.base_dir, a.out, a.n, a.overwrite)
    if a.stage in ("plot", "all"):
        plot(cases, a.out, a.e_norm)


if __name__ == "__main__":
    main()
