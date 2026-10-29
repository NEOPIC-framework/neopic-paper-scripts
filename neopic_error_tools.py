"""
Shared helpers for the NEOPIC error analyses (teacher forcing and in-loop).

Raw results are stored as per-time-step *sums* (numerator and reference norm),
not as ready-made relative errors. Any normalization can then be chosen at the
plotting stage without recomputing:

    E-field  : "fixed"    -> sum|E - E_ref| / max_t sum|E_ref|   (default, recommended)
               "relative" -> sum|E - E_ref| / sum|E_ref(t)|      (per-time relative, old definition)
    velocity : sum|v - v_ref| / sum|v_ref(t)|
    position : mean periodic distance per coordinate / L          (origin independent)

All sums are over particles; the per-component values are kept and summed
over components when the metric is formed.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import linregress  # noqa: E402

# ---------------------------------------------------------------------------
# Plot style (shared by all figures)
# ---------------------------------------------------------------------------
PLOT_STYLE = {
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 11,
    "lines.linewidth": 2.0,
}
plt.rcParams.update(PLOT_STYLE)

# One fixed colour per training resolution, used in every figure
TRAIN_COLORS = {
    "50k": "tab:blue",
    "100k": "tab:orange",
    "200k": "tab:green",
    "400k": "tab:red",
    "800k": "tab:purple",
    "1600k": "tab:brown",
}

QUANTITY_LABELS = {
    "E": r"$L_1$ electric-field error",
    "x": r"$\langle d_{\rm per}(x,x_{\rm ref})\rangle_p\,/\,L$",
    "v": r"$\|v-v_{\rm ref}\|_1\,/\,\|v_{\rm ref}\|_1$",
}


def res_to_int(label):
    """'50k' -> 50000, '1600k' -> 1600000."""
    label = label.strip().lower()
    if label.endswith("k"):
        return int(float(label[:-1]) * 1000)
    if label.endswith("m"):
        return int(float(label[:-1]) * 1_000_000)
    return int(label)


# ---------------------------------------------------------------------------
# Error sums for one time step
# ---------------------------------------------------------------------------
def particles_first(a):
    """Return a (Np, d) array whether the input is (Np, d) or (d, Np)."""
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[0] <= 3 < a.shape[1]:
        return a.T
    return a


def l1_sums(pred, ref):
    """Per-component sum_p |pred - ref| and sum_p |ref|; inputs (Np, d)."""
    pred = particles_first(pred)
    ref = particles_first(ref)
    return np.abs(pred - ref).sum(axis=0), np.abs(ref).sum(axis=0)


def periodic_l1_sum(pred, ref, L):
    """Per-component sum_p of the periodic (minimum-image) distance."""
    pred = particles_first(pred)
    ref = particles_first(ref)
    d = np.abs(pred - ref) % L
    return np.minimum(d, L - d).sum(axis=0)


# ---------------------------------------------------------------------------
# From stored sums to error time series
# ---------------------------------------------------------------------------
def e_field_error(rec, norm="fixed"):
    num = rec["E_num"].sum(axis=1)
    ref = rec["E_ref"].sum(axis=1)
    if norm == "fixed":
        return num / ref.max()
    if norm == "relative":
        return num / np.where(ref > 0, ref, np.nan)
    if norm == "absolute":
        return num / float(rec["N"])
    raise ValueError(f"unknown normalization {norm}")


def velocity_error(rec):
    return rec["v_num"].sum(axis=1) / rec["v_ref"].sum(axis=1)


def position_error(rec):
    n, d = int(rec["N"]), rec["x_num"].shape[1]
    return rec["x_num"].sum(axis=1) / (n * d * float(rec["L"]))


def error_series(rec, quantity, e_norm="fixed"):
    if quantity == "E":
        return e_field_error(rec, e_norm)
    if quantity == "v":
        return velocity_error(rec)
    if quantity == "x":
        return position_error(rec)
    raise ValueError(quantity)


def time_window(series, t_max=None):
    """Restrict a time series to steps [0, t_max) (None = full horizon)."""
    return series if t_max is None else series[: int(t_max)]


def summarize(series):
    s = series[np.isfinite(series)]
    return float(np.mean(s)), float(np.median(s))


# ---------------------------------------------------------------------------
# Fitting and plotting
# ---------------------------------------------------------------------------
def fit_powerlaw(x, y):
    """Least-squares fit of y = C x^{-p} in log-log space; returns C, p."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    slope, intercept, *_ = linregress(np.log10(x[ok]), np.log10(y[ok]))
    return 10.0 ** intercept, -slope


def e_axis_label(e_norm):
    return {
        "fixed": r"$\|E-E_{\rm ref}\|_1\,/\,\max_t\|E_{\rm ref}\|_1$",
        "relative": r"$\|E-E_{\rm ref}\|_1\,/\,\|E_{\rm ref}\|_1$",
        "absolute": r"$\|E-E_{\rm ref}\|_1\,/\,N_p$",
    }[e_norm]


def ylabel_for(quantity, e_norm="fixed"):
    return e_axis_label(e_norm) if quantity == "E" else QUANTITY_LABELS[quantity]


def plot_lines_with_fit(x, series, xlabel, ylabel, fname, fits=None,
                        colors=None, legend_title=None, vline=None, logx=True):
    """
    series : dict label -> y-values (same length as x)
    fits   : dict label -> boolean mask (or None for all points); each listed
             series is fitted with C x^{-p} on the masked points
    """
    fits = fits or {}
    x = np.asarray(x, float)
    if not any(np.any(np.isfinite(np.asarray(y, float))) for y in series.values()):
        print(f"    no data for {fname}, skipped")
        return
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for label, y in series.items():
        c = None if colors is None else colors.get(label)
        ax.plot(x, y, "-o", color=c, markersize=6, label=label)
        if label in fits:
            m = np.ones_like(x, bool) if fits[label] is None else np.asarray(fits[label])
            C, p = fit_powerlaw(x[m], np.asarray(y)[m])
            xx = np.logspace(np.log10(x[m].min()), np.log10(x[m].max()), 100)
            ax.plot(xx, C * xx ** (-p), "-.", color=c or "k", linewidth=2.5,
                    label=f"{label} fit: $N^{{{-p:.2f}}}$")
            print(f"    fit {label}: error = {C:.3e} * N^({-p:+.3f})")
    if vline is not None:
        ax.axvline(vline, color="0.5", linestyle=":", linewidth=1.5)
    ax.set_xscale("log" if logx else "linear")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title=legend_title)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


def plot_time_histories(histories, fname, e_norm="fixed", colors=None,
                        legend_title=None, dt=None):
    """
    histories : dict label -> record (npz-like); plots E, x, v in three panels.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for label, rec in histories.items():
        c = None if colors is None else colors.get(label)
        for ax, q in zip(axes, ("E", "x", "v")):
            y = error_series(rec, q, e_norm)
            t = np.arange(len(y)) * (dt if dt else 1)
            ax.semilogy(t, y, color=c, label=label)
    for ax, q in zip(axes, ("E", "x", "v")):
        ax.set_xlabel("Time" if dt else "Time step")
        ax.set_ylabel(ylabel_for(q, e_norm), fontsize=12)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(title=legend_title)
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)
