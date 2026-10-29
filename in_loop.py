#!/usr/bin/env python3
"""
In-loop (ML-in-the-loop) error analysis for the 2D-2V weak Landau damping case.

The NEOPIC runs (model advances the particles itself) are compared particle by
particle with PIF reference runs that start from the same initial particles.

Studies (--study, several allowed)
    scaling      every trained model x every evaluation resolution, against the
                 references in --reference (default: cic and hifi)
    models       trained models against the largest trained model (REF_MODEL)
    wavenumbers  REF_MODEL evaluated at other wave numbers (generalization)
    miniapps     REF_MODEL evaluated on the other mini-apps (generalization)

References (--reference)
    cic          PIF with cloud-in-cell shape = the configuration the model was
                 trained on (isolates the error of the learned operator)
    hifi         PIF with 4th-order shape (high-fidelity reference)

Usage
    python in_loop.py all                                   # all studies, compute + plot
    python in_loop.py compute --study scaling               # only compute raw sums
    python in_loop.py plot --study scaling wavenumbers      # only plots (from raw sums)
    python in_loop.py all --study wavenumbers --reference cic hifi

Raw results : <out>/raw/<study>/<reference>/<case>.npz  (per-step sums)
Figures/CSV : <out>/<study>/<reference>/
"""

import argparse
import csv
import os

import numpy as np

import neopic_error_tools as T

# ============================================================
# Configuration (edit here) -- PLEASE CHECK THE PATH TEMPLATES
# ============================================================
BASE_DIR = "."                       # can be overridden with --base-dir
OUT_DIR = "ml_in_loop_analysis_final"

TRAIN_RES = ["50k", "100k", "200k", "400k", "800k"]
EVAL_RES = ["50k", "100k", "200k", "400k", "800k", "1600k"]
K_TRAIN = 0.5

MODEL_KEYS = ("Eout", "pos", "vel")          # datasets in Inference_*.h5
REF_KEYS = ("Eout_pif", "pos_pif", "vel_pif")  # datasets in Reference_pif_*.h5

# --- scaling study --------------------------------------------------------
# {base}, {train}, {res} (e.g. 1600k), {n} (e.g. 1600000)
SCALING_MODEL_FILE = "{base}/{train}/velocity/eval_{res}/Inference_{n}.h5"
SCALING_REF_FILE = {
    "cic": "{base}/800k/cic_shape/eval_{res}/Reference_pif_{n}.h5",
    "hifi": "{base}/50k/velocity/eval_{res}/Reference_pif_{n}.h5",
}
# trained model whose curve is fitted, per reference (None = no fit). Against
# the CIC teacher the per-model curves are not expected to follow a power law
# (shared sampling noise, train/inference mismatch); the diagonal plot
# (train N = inference N) carries the rate there.
SCALING_FIT_MODEL = {"cic": None, "hifi": "800k"}
# Quantities fitted on the diagonal plot (train N = inference N), per reference.
# For CIC, position and velocity show no clean power law, so only E is fitted.
DIAGONAL_FITS = {"cic": ["E-field"], "hifi": ["E-field", "Position", "Velocity"]}
SCALING_FIT_MIN_N = 0                # fit only reference N >= this value
SCALING_HISTORY_RES = "1600k"        # resolution for the time-history figure

# --- models study (trained models vs the largest trained model) -----------
REF_MODEL = "800k"
MODELS_EVAL_RES = "1600k"
MODELS_FIT_MAX_N = 200_000           # fit only training N <= this value

# --- generalization studies (REF_MODEL, one resolution) ------------------
GEN_RES = "1600k"
# {base}, {case}, {n}
GEN_MODEL_FILE = "{base}/" + REF_MODEL + "/{case}/cic_shape/Inference_{n}.h5"
GEN_REF_FILE = {
    "cic": "{base}/" + REF_MODEL + "/{case}/cic_shape/Reference_pif_{n}.h5",
    "hifi": "{base}/" + REF_MODEL + "/{case}/Reference_pif_{n}.h5",
}
# case directory, wave number (sets L = 2 pi / k), optional time window (steps)
WAVENUMBER_CASES = [
    ("eval_k0p125_1600k", 0.125, None),
    ("eval_k0p25_1600k", 0.25, None),
    ("eval_k0p5_1600k", 0.5, None),
    ("eval_k0p75_1600k", 0.75, None),
    ("eval_k1p0_1600k", 1.0, None),
]
MINIAPP_CASES = [
    ("weakLandau", 0.5, None),
    ("strongLandau", 0.5, None),
    ("tsi", 0.5, None),       # set a step limit (e.g. saturation) to exclude
    ("bti", 0.21, None),      # the nonlinear phase from the time average
]
MINIAPP_LABELS = {"weakLandau": "Weak Landau", "strongLandau": "Strong Landau",
                  "tsi": "Two-stream", "bti": "Bump-on-tail"}


# ============================================================
# Computing raw per-step sums
# ============================================================
def compute_record(model_file, ref_file, L, ref_keys=REF_KEYS, desc=""):
    import h5py
    from tqdm import tqdm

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
            rec["x_num"].append(T.periodic_l1_sum(Pm[t], Pr[t], L))
    rec = {k: np.asarray(v) for k, v in rec.items()}
    rec.update(N=n, L=L)
    return rec


def run_case(model_file, ref_file, L, raw_file, overwrite, ref_keys=REF_KEYS):
    if os.path.exists(raw_file) and not overwrite:
        return
    for f in (model_file, ref_file):
        if not os.path.exists(f):
            print(f"  missing {f}, skipping")
            return
    print(f"  {model_file}\n    vs {ref_file}")
    rec = compute_record(model_file, ref_file, L, ref_keys, desc=os.path.basename(raw_file))
    os.makedirs(os.path.dirname(raw_file), exist_ok=True)
    np.savez(raw_file, **rec, model_file=model_file, ref_file=ref_file)


def load(raw_file):
    return dict(np.load(raw_file)) if os.path.exists(raw_file) else None


def raw(out, study, ref, case):
    return os.path.join(out, "raw", study, ref, f"{case}.npz")


# ============================================================
# Studies
# ============================================================
def l_train():
    return 2.0 * np.pi / K_TRAIN


def scaling(stage, refs, base, out, overwrite, e_norm):
    for ref in refs:
        print(f"[scaling] reference = {ref}")
        if stage in ("compute", "all"):
            for res in EVAL_RES:
                n = T.res_to_int(res)
                rf = SCALING_REF_FILE[ref].format(base=base, res=res, n=n)
                for tr in TRAIN_RES:
                    mf = SCALING_MODEL_FILE.format(base=base, train=tr, res=res, n=n)
                    run_case(mf, rf, l_train(), raw(out, "scaling", ref, f"{tr}_eval{res}"),
                             overwrite)
        if stage in ("plot", "all"):
            fig_dir = os.path.join(out, "scaling", ref)
            os.makedirs(fig_dir, exist_ok=True)
            n_ref = np.array([T.res_to_int(r) for r in EVAL_RES])
            rows = []
            series_by_q = {}
            for q in ("E", "x", "v"):
                series = {}
                for tr in TRAIN_RES:
                    vals = []
                    for res in EVAL_RES:
                        rec = load(raw(out, "scaling", ref, f"{tr}_eval{res}"))
                        if rec is None:
                            vals.append(np.nan)
                            continue
                        m, md = T.summarize(T.error_series(rec, q, e_norm))
                        vals.append(m)
                        rows.append([q, tr, res, m, md])
                    series[f"{tr} trained"] = np.array(vals)
                series_by_q[q] = series
                fit_model = (SCALING_FIT_MODEL.get(ref) if isinstance(SCALING_FIT_MODEL, dict)
                             else SCALING_FIT_MODEL)
                fits = ({f"{fit_model} trained": n_ref >= SCALING_FIT_MIN_N}
                        if fit_model else None)
                print(f"  {q}:")
                T.plot_lines_with_fit(
                    n_ref, series, "Reference PIF particle number",
                    "Time-averaged " + T.ylabel_for(q, e_norm),
                    os.path.join(fig_dir, f"{q}_vs_N_{e_norm}.png"), fits=fits,
                    colors={f"{t} trained": T.TRAIN_COLORS[t] for t in TRAIN_RES})
            write_csv(os.path.join(fig_dir, f"summary_{e_norm}.csv"),
                      ["quantity", "train", "eval", "mean", "median"], rows)
            plot_diagonal(series_by_q, ref, fig_dir, e_norm)
            hist = {f"{tr} trained": load(raw(out, "scaling", ref, f"{tr}_eval{SCALING_HISTORY_RES}"))
                    for tr in TRAIN_RES}
            hist = {k: v for k, v in hist.items() if v is not None}
            if hist:
                T.plot_time_histories(
                    hist, os.path.join(fig_dir, f"time_history_{SCALING_HISTORY_RES}_{e_norm}.png"),
                    e_norm, colors={f"{t} trained": T.TRAIN_COLORS[t] for t in TRAIN_RES},
                    legend_title=f"Evaluated at {SCALING_HISTORY_RES}")


def plot_diagonal(series_by_q, ref, fig_dir, e_norm):
    """Errors of each model at its own training resolution (train N = inference N)."""
    diag_res = [tr for tr in TRAIN_RES if tr in EVAL_RES]
    if not diag_res:
        return
    n_diag = np.array([T.res_to_int(tr) for tr in diag_res])
    names = {"E": "E-field", "x": "Position", "v": "Velocity"}
    diag = {names[q]: np.array([series_by_q[q][f"{tr} trained"][EVAL_RES.index(tr)]
                                for tr in diag_res]) for q in ("E", "x", "v")}
    print("  diagonal (train N = inference N):")
    T.plot_lines_with_fit(
        n_diag, diag, "Training = inference particle number",
        "Time-averaged error", os.path.join(fig_dir, f"diagonal_{e_norm}.png"),
        fits={k: None for k in DIAGONAL_FITS.get(ref, list(diag)) if k in diag},
        colors={"E-field": "tab:blue", "Position": "tab:green", "Velocity": "tab:red"},
        legend_title=f"Reference: {ref}")


def models(stage, base, out, overwrite, e_norm):
    n = T.res_to_int(MODELS_EVAL_RES)
    others = [t for t in TRAIN_RES if t != REF_MODEL]
    ref_name = f"model{REF_MODEL}"
    if stage in ("compute", "all"):
        rf = SCALING_MODEL_FILE.format(base=base, train=REF_MODEL, res=MODELS_EVAL_RES, n=n)
        for tr in others:
            mf = SCALING_MODEL_FILE.format(base=base, train=tr, res=MODELS_EVAL_RES, n=n)
            run_case(mf, rf, l_train(), raw(out, "models", ref_name, tr), overwrite,
                     ref_keys=MODEL_KEYS)
    if stage in ("plot", "all"):
        fig_dir = os.path.join(out, "models", ref_name)
        os.makedirs(fig_dir, exist_ok=True)
        recs = {tr: load(raw(out, "models", ref_name, tr)) for tr in others}
        recs = {k: v for k, v in recs.items() if v is not None}
        n_train = np.array([T.res_to_int(t) for t in recs])
        rows = []
        for q in ("E", "x", "v"):
            means = []
            for tr, rec in recs.items():
                m, md = T.summarize(T.error_series(rec, q, e_norm))
                means.append(m)
                rows.append([q, tr, m, md])
            T.plot_lines_with_fit(
                n_train, {"mean over time": np.array(means)}, "Training particle number",
                "Time-averaged " + T.ylabel_for(q, e_norm), os.path.join(fig_dir, f"{q}_vs_train_N_{e_norm}.png"),
                fits={"mean over time": n_train <= MODELS_FIT_MAX_N} if q == "E" else None,
                legend_title=f"Reference: {REF_MODEL} model at {MODELS_EVAL_RES}")
        write_csv(os.path.join(fig_dir, f"summary_{e_norm}.csv"),
                  ["quantity", "train", "mean", "median"], rows)


def generalization(study, cases, stage, refs, base, out, overwrite, e_norm):
    n = T.res_to_int(GEN_RES)
    for ref in refs:
        print(f"[{study}] reference = {ref}")
        if stage in ("compute", "all"):
            for case, k, _ in cases:
                mf = GEN_MODEL_FILE.format(base=base, case=case, n=n)
                rf = GEN_REF_FILE[ref].format(base=base, case=case, n=n)
                run_case(mf, rf, 2.0 * np.pi / k, raw(out, study, ref, case), overwrite)
        if stage not in ("plot", "all"):
            continue
        fig_dir = os.path.join(out, study, ref)
        os.makedirs(fig_dir, exist_ok=True)
        recs, rows = {}, []
        for case, k, tmax in cases:
            rec = load(raw(out, study, ref, case))
            if rec is None:
                continue
            label = f"k = {k}" if study == "wavenumbers" else MINIAPP_LABELS.get(case, case)
            recs[label] = (rec, k, tmax)
        if not recs:
            continue
        summary = {q: [] for q in ("E", "x", "v")}
        for label, (rec, k, tmax) in recs.items():
            for q in summary:
                m, md = T.summarize(T.time_window(T.error_series(rec, q, e_norm), tmax))
                summary[q].append(m)
                rows.append([q, label, k, tmax, m, md])
        write_csv(os.path.join(fig_dir, f"summary_{e_norm}.csv"),
                  ["quantity", "case", "k", "t_max_steps", "mean", "median"], rows)
        T.plot_time_histories({lbl: r for lbl, (r, _, _) in recs.items()},
                              os.path.join(fig_dir, f"time_history_{e_norm}.png"), e_norm,
                              legend_title="Wave number" if study == "wavenumbers" else "Mini-app")
        if study == "wavenumbers":
            ks = np.array([k for (_, k, _) in recs.values()])
            for q in summary:
                T.plot_lines_with_fit(
                    ks, {"mean over time": np.array(summary[q])}, "Wave number $k$",
                    "Time-averaged " + T.ylabel_for(q, e_norm),
                    os.path.join(fig_dir, f"{q}_vs_k_{e_norm}.png"), vline=K_TRAIN,
                    legend_title=f"Trained at k = {K_TRAIN} (dotted line)")
        else:
            plot_bars(list(recs), summary, e_norm, os.path.join(fig_dir, f"bars_{e_norm}.png"))


def plot_bars(labels, summary, e_norm, fname):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, q in zip(axes, ("E", "x", "v")):
        ax.bar(labels, summary[q], color="tab:purple")
        ax.set_yscale("log")
        ax.set_ylabel("Time-averaged " + T.ylabel_for(q, e_norm), fontsize=11)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def write_csv(fname, header, rows):
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ============================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["compute", "plot", "all"])
    ap.add_argument("--study", nargs="+", default=["scaling", "models", "wavenumbers", "miniapps"],
                    choices=["scaling", "models", "wavenumbers", "miniapps"])
    ap.add_argument("--reference", nargs="+", default=None, choices=["cic", "hifi"],
                    help="default: cic and hifi for scaling, cic for the generalization studies")
    ap.add_argument("--base-dir", default=BASE_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--e-norm", default="fixed", choices=["fixed", "relative", "absolute"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    if "scaling" in a.study:
        scaling(a.stage, a.reference or ["cic", "hifi"], a.base_dir, a.out, a.overwrite, a.e_norm)
    if "models" in a.study:
        models(a.stage, a.base_dir, a.out, a.overwrite, a.e_norm)
    if "wavenumbers" in a.study:
        generalization("wavenumbers", WAVENUMBER_CASES, a.stage, a.reference or ["cic"],
                       a.base_dir, a.out, a.overwrite, a.e_norm)
    if "miniapps" in a.study:
        generalization("miniapps", MINIAPP_CASES, a.stage, a.reference or ["cic"],
                       a.base_dir, a.out, a.overwrite, a.e_norm)


if __name__ == "__main__":
    main()
