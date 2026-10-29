#!/usr/bin/env python3
"""
Teacher-forcing error analysis for the 2D-2V weak Landau damping test case.

Every trained model (TRAIN_RES) is evaluated on the PIF (CIC) data at every
evaluation resolution (EVAL_RES): at each stored time step the model is applied
to the *reference* particle positions and its field is compared with the PIF
field at those positions. No time stepping by the model is involved.

Usage
-----
    python teacher_forcing.py evaluate      # GPU: run the models, store raw sums
    python teacher_forcing.py plot          # CPU: heat map, scaling plots, CSV
    python teacher_forcing.py all           # both

Useful options
    --eval-suffix _seed2   use an independent evaluation data set
                           (file name ..._{res}_seed2.h5, see EVAL_FILE)
    --e-norm fixed|relative|absolute       E-field normalization in the plots
    --time-history         also plot error vs time for every (train, eval) pair
    --overwrite            recompute raw results that already exist

Raw results : <out>/raw/tf_train<train>_eval<eval>.npz  (E_num, E_ref per step)
Figures/CSV : <out>/
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

import neopic_error_tools as T
import matplotlib.pyplot as plt

# ============================================================
# Configuration (edit here)
# ============================================================
TRAIN_RES = ["50k", "100k", "200k", "400k", "800k"]
EVAL_RES = ["50k", "100k", "200k", "400k", "800k", "1600k"]

# Directory containing one sub-directory per trained model (50k, 100k, ...)
MODEL_ROOT = os.environ.get("NEOPIC_MODEL_ROOT", "particle_weakLandau")
YAML_NAME = "electrostatic_plasma2d_pif_train_weakLandau.yaml"
CHECKPOINT = "model_epoch250.pt"   # checkpoint inside cfg["train"]["trainDir"]

# Evaluation data. {res} = '50k', ..., {suffix} = --eval-suffix (default '')
EVAL_FILE = os.path.join(os.environ.get("NEOPIC_DATA_ROOT", "."),
                         "Datasets_2D_electrostatic_plasma/2D_PIF_weakLandau_{res}{suffix}.h5")
EVAL_POS_KEY = "pos_weakLandau_pif_{res}"
EVAL_E_KEY = "Eout_weakLandau_pif_{res}"

LX = LY = 4.0 * np.pi            # domain size (k = 0.5)
DEVICE = "cuda"
OUT_DIR = "teacher_forcing_results_250epochs"

# Power-law fits in the plots
# Fits on individual curves are off by default: the per-model curves mix the
# learning error with the train/inference mismatch and are not expected to follow
# a power law. The rate is shown on the diagonal (train N = eval N) instead.
ROW_FITS = []   # e.g. ["200k", "400k", "800k"]: error vs eval N, for eval N <= train N
COL_FITS = []   # e.g. ["800k", "1600k"]: error vs train N, at these eval resolutions

# Root of the operator-learning code (for `training.` and `operator_learning.`)
CODE_ROOT = os.environ.get("NEOPIC_CODE_ROOT",
                           str(Path(__file__).resolve().parents[3]))


# ============================================================
# Evaluation (GPU)
# ============================================================
def load_model(train_res):
    import yaml
    from training.train_fno import FourierNeuralOperator

    folder = os.path.join(MODEL_ROOT, train_res)
    with open(os.path.join(folder, YAML_NAME)) as f:
        cfg = yaml.safe_load(f)
    checkpoint = str(Path(cfg["train"]["trainDir"]) / CHECKPOINT)
    model = FourierNeuralOperator(checkpoint=checkpoint, eval_only=True,
                                  device=DEVICE, data_class="pic")
    return model, cfg


def evaluate(train_list, eval_list, suffix, out_dir, overwrite):
    import h5py
    import cupy as cp
    import torch
    from tqdm import tqdm
    from operator_learning.data.pic_dataset import normalize_per_sample

    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    for train_res in train_list:
        todo = [e for e in eval_list
                if overwrite or not os.path.exists(raw_path(raw_dir, train_res, e))]
        if not todo:
            print(f"[{train_res}] all evaluations exist, skipping")
            continue

        model, cfg = load_model(train_res)
        with h5py.File(cfg["data"]["dataFile"], "r") as f:
            out_mean = cp.asarray(f["infos"]["output_mean"][()], dtype=cp.float32)
            out_std = cp.asarray(f["infos"]["output_std"][()], dtype=cp.float32)

        for eval_res in todo:
            n_eval = T.res_to_int(eval_res)
            # Charge normalization as in the training set-up; Q * N = -Lx*Ly
            q = -(LX * LY) / n_eval
            scale = q * n_eval / np.sqrt(LX * LY)
            fname = EVAL_FILE.format(res=eval_res, suffix=suffix)
            print(f"[{train_res}] evaluating on {fname}")

            e_num, e_ref = [], []
            with h5py.File(fname, "r") as f:
                pos_ds = f[EVAL_POS_KEY.format(res=eval_res)]
                e_ds = f[EVAL_E_KEY.format(res=eval_res)]
                for it in tqdm(range(pos_ds.shape[0]), desc=f"{train_res}->{eval_res}"):
                    pos = cp.asarray(pos_ds[it], dtype=cp.float32).swapaxes(-1, -2)
                    e_true = cp.asarray(e_ds[it], dtype=cp.float32).swapaxes(-1, -2)

                    inputs = pos[None, :, :].copy()
                    inputs[:, 0, :] = normalize_per_sample(inputs[:, 0, :])
                    inputs[:, 1, :] = normalize_per_sample(inputs[:, 1, :])
                    with torch.no_grad():
                        pred = model(inputs).squeeze().copy()

                    # undo output normalization, physical scaling, zero mean
                    for c in range(2):
                        pred[c] = pred[c] * out_std[c] + out_mean[c]
                    pred *= scale
                    pred -= pred.mean(axis=1, keepdims=True)

                    e_num.append(cp.abs(pred - e_true).sum(axis=1).get())
                    e_ref.append(cp.abs(e_true).sum(axis=1).get())

            np.savez(raw_path(raw_dir, train_res, eval_res),
                     E_num=np.asarray(e_num), E_ref=np.asarray(e_ref),
                     N=n_eval, train=train_res, eval=eval_res, suffix=suffix)

        del model


def raw_path(raw_dir, train_res, eval_res):
    return os.path.join(raw_dir, f"tf_train{train_res}_eval{eval_res}.npz")


# ============================================================
# Plotting (CPU)
# ============================================================
def load_matrix(raw_dir, train_list, eval_list, e_norm):
    mean = np.full((len(train_list), len(eval_list)), np.nan)
    median = np.full_like(mean, np.nan)
    records = {}
    for i, tr in enumerate(train_list):
        for j, ev in enumerate(eval_list):
            p = raw_path(raw_dir, tr, ev)
            if not os.path.exists(p):
                print(f"missing {p}")
                continue
            rec = dict(np.load(p))
            records[(tr, ev)] = rec
            mean[i, j], median[i, j] = T.summarize(T.e_field_error(rec, e_norm))
    return mean, median, records


def plot_heatmap(matrix, train_list, eval_list, label, fname, note=None):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    im = ax.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(eval_list)), eval_list)
    ax.set_yticks(range(len(train_list)), train_list)
    ax.set_xlabel("Evaluation particle number")
    ax.set_ylabel("Training particle number")
    cbar = fig.colorbar(im)
    cbar.set_label(label, fontsize=12)
    vmid = np.nanmin(matrix) + 0.5 * (np.nanmax(matrix) - np.nanmin(matrix))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.2e}", ha="center", va="center",
                        fontsize=9, color="black" if matrix[i, j] > vmid else "white")
    if note:
        ax.set_title(note, fontsize=11)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def plot(train_list, eval_list, out_dir, e_norm, time_history, suffix):
    raw_dir = os.path.join(out_dir, "raw")
    mean, median, records = load_matrix(raw_dir, train_list, eval_list, e_norm)
    tag = f"_{e_norm}"
    ylabel = "Time-averaged " + T.e_axis_label(e_norm)

    # CSV with both statistics
    import csv
    with open(os.path.join(out_dir, f"teacher_forcing_summary{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["train", "eval", "mean_E", "median_E"])
        for i, tr in enumerate(train_list):
            for j, ev in enumerate(eval_list):
                w.writerow([tr, ev, mean[i, j], median[i, j]])

    note = None
    if not suffix:
        note = ("Note: evaluation data = training data set; cells with "
                "train = eval contain training samples")
        print("WARNING: " + note)
    plot_heatmap(mean, train_list, eval_list, ylabel,
                 os.path.join(out_dir, f"heatmap{tag}.png"), note)

    n_eval = np.array([T.res_to_int(e) for e in eval_list])
    n_train = np.array([T.res_to_int(t) for t in train_list])

    # error vs evaluation particle number, one line per trained model
    print("Fits vs evaluation particle number:")
    series = {f"{tr} trained": mean[i] for i, tr in enumerate(train_list)}
    colors = {f"{tr} trained": T.TRAIN_COLORS.get(tr) for tr in train_list}
    fits = {f"{tr} trained": n_eval <= T.res_to_int(tr)
            for tr in ROW_FITS if tr in train_list}
    T.plot_lines_with_fit(n_eval, series, "Evaluation particle number", ylabel,
                          os.path.join(out_dir, f"vs_eval_N{tag}.png"),
                          fits=fits, colors=colors)

    # error vs training particle number, one line per evaluation resolution
    print("Fits vs training particle number:")
    series = {f"eval {ev}": mean[:, j] for j, ev in enumerate(eval_list)}
    colors = {f"eval {ev}": T.TRAIN_COLORS.get(ev) for ev in eval_list}
    fits = {f"eval {ev}": None for ev in COL_FITS if ev in eval_list}
    T.plot_lines_with_fit(n_train, series, "Training particle number", ylabel,
                          os.path.join(out_dir, f"vs_train_N{tag}.png"),
                          fits=fits, colors=colors)

    # diagonal: each model evaluated at its own training resolution
    diag = [(i, eval_list.index(tr)) for i, tr in enumerate(train_list) if tr in eval_list]
    if diag:
        print("Fit on the diagonal (train N = eval N):")
        n_diag = np.array([T.res_to_int(train_list[i]) for i, _ in diag])
        T.plot_lines_with_fit(n_diag, {"train N = eval N": np.array([mean[i, j] for i, j in diag])},
                              "Training = evaluation particle number", ylabel,
                              os.path.join(out_dir, f"diagonal{tag}.png"),
                              fits={"train N = eval N": None},
                              colors={"train N = eval N": "tab:blue"})

    if time_history:
        ncol = 3
        nrow = int(np.ceil(len(eval_list) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4.5 * nrow),
                                 sharex=True, sharey=True, squeeze=False)
        for ax, ev in zip(axes.flat, eval_list):
            for tr in train_list:
                if (tr, ev) in records:
                    ax.semilogy(T.e_field_error(records[(tr, ev)], e_norm),
                                color=T.TRAIN_COLORS.get(tr), label=f"{tr} trained")
            ax.set_title(f"Evaluation: {ev}")
            ax.grid(True, which="both", alpha=0.3)
        axes.flat[0].legend(fontsize=9)
        fig.supxlabel("Time step")
        fig.supylabel(T.e_axis_label(e_norm), fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"time_history{tag}.png"), dpi=300)
        plt.close(fig)


# ============================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["evaluate", "plot", "all"])
    ap.add_argument("--train", nargs="+", default=TRAIN_RES)
    ap.add_argument("--eval", nargs="+", default=EVAL_RES)
    ap.add_argument("--eval-suffix", default="",
                    help="suffix of an independent evaluation data set, e.g. _seed2")
    ap.add_argument("--out", default=None, help=f"output directory (default {OUT_DIR}[suffix])")
    ap.add_argument("--e-norm", default="fixed", choices=["fixed", "relative", "absolute"])
    ap.add_argument("--time-history", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = args.out or OUT_DIR + args.eval_suffix
    os.makedirs(out_dir, exist_ok=True)

    if args.stage in ("evaluate", "all"):
        sys.path.insert(0, CODE_ROOT)
        evaluate(args.train, args.eval, args.eval_suffix, out_dir, args.overwrite)
    if args.stage in ("plot", "all"):
        plot(args.train, args.eval, out_dir, args.e_norm, args.time_history, args.eval_suffix)


if __name__ == "__main__":
    main()
