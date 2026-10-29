#!/usr/bin/env python3
"""
Figures (PDF) and summary numbers for the numerical-results section of the
NEOPIC paper, made from the stored raw data only (no GPU, no h5 files).

All figures are drawn at their final printed size for the elsarticle preprint
layout (text width 4.77 in), so that they are included with
\\includegraphics[width=\\linewidth] and the fonts print at 7.5--8.5 pt.

Usage
    python make_paper_figures.py --data <paper>/figures --out <paper>/figures
    python make_paper_figures.py --data ... --out ... --only timing cyclotron
    python make_paper_figures.py --data ... --out ... --only implicit1d
    python make_paper_figures.py --data ... --out ... --only dtconv

Data layout below <data> (as copied into the paper repository)
    teacher_forcing/raw/tf_train<tr>_eval<ev>.npz
    in_loop/raw/{scaling/{cic,hifi},wavenumbers/cic,miniapps/cic}/*.npz
    2D_mini_apps_results/ml_in_loop_analysis_final/Np_1million/raw/<case>.npz
    2D_mini_apps_results/<case>/diagnostics/{pred,ref}_*.npz
    2D_mini_apps_results/cyclotron/with_snapshots_additional_diagnostics/{diagnostics,snapshots}
    3D_mini_app_results/{4,5}_mini_apps_model/<case>/diagnostics/{pred,ref}_*.npz
    performance_timings/timings_*.txt
    performance_timings/cost_models.csv   (collect_cost_models.py)
    1D_implicit_results/weakLandau/{explicit,implicit}_NEOPIC/eval_<dt>/diagnostics/{pred,ref}_*.npz
    dt_convergence/{raw/<comparison>/<dt>.npz, conservation_vs_dt.csv}   (dt_convergence.py)

Only numpy and matplotlib are needed.
"""

import argparse
import glob
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib import ticker  # noqa: E402

# =============================================================================
# Style: printed size (elsarticle preprint, \textwidth = 4.77 in)
# =============================================================================
TEXTW = 4.77
STYLE = {
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "legend.title_fontsize": 7,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "0.8",
    "legend.borderpad": 0.3,
    "legend.labelspacing": 0.25,
    "legend.handlelength": 2.2,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.0,
    "lines.linewidth": 1.5,
    "lines.markersize": 3.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.4,
    "axes.grid": True,
    "axes.grid.which": "major",
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
}
plt.rcParams.update(STYLE)

# Line widths: references wide underneath, NEOPIC narrower on top
LW_REF, LW_PRED, LW_THICK = 2.2, 1.4, 2.0

METHOD_COLORS = {"pic": "tab:blue", "pif": "tab:orange", "bh": "tab:gray",
                 "neopic": "tab:red", "neopic4": "tab:red", "neopic5": "tab:purple"}
METHOD_NAMES = {"pic": "PIC", "pif": "PIF", "bh": "Barnes$\\mathrm{–}$Hut", "neopic": "NEOPIC",
                "neopic4": "NEOPIC (4 mini-apps)", "neopic5": "NEOPIC (5 mini-apps)"}
SHORT = {"pic": "PIC", "pif": "PIF", "bh": "BH"}
TRAIN_RES = ["50k", "100k", "200k", "400k", "800k"]
EVAL_RES = ["50k", "100k", "200k", "400k", "800k", "1600k"]
TRAIN_COLORS = {"50k": "tab:blue", "100k": "tab:orange", "200k": "tab:green",
                "400k": "tab:red", "800k": "tab:purple", "1600k": "tab:brown"}
TRAIN_LINE = dict(color="0.45", linestyle=":", linewidth=1.1)
TIME = r"$t\,\omega_p$"
CASE_LABELS = {"weakLandau": "Weak Landau", "strongLandau": "Strong Landau",
               "tsi": "Two-stream", "bti": "Bump-on-tail", "cyclotron": "Cyclotron",
               "penning": "Penning trap"}
Q_LABEL = {"E": r"$e_E$", "x": r"$e_x$", "v": r"$e_v$"}
Q_NAME = {"E": "electric field", "x": "position", "v": "velocity"}

# Linear theory for the field energy W ~ exp(rate t) (rate = 2 gamma), with the
# time at which the line is matched to the reference
THEORY = {
    "weakLandau": [dict(rate=-0.3066, anchor=2.5, label="linear damping")],
    "strongLandau": [dict(rate=-0.562, anchor=2.5, label="linear damping"),
                     dict(rate=0.168, anchor=20.6, label="growth (secondary)")],
    "tsi": [dict(rate=0.4952, anchor=8.0, label="linear growth")],
    "bti": [dict(rate=0.356, anchor=8.0, label="linear growth")],
}
THEORY_STYLE = dict(color="k", linestyle="-.", linewidth=0.9)

SUMMARY = []          # lines collected for summary.txt


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    SUMMARY.append(s)


def _sci_label(v, pos=None):
    if v <= 0:
        return ""
    e = int(np.floor(np.log10(v) + 1e-9))
    m = int(round(v / 10 ** e))
    return rf"$10^{{{e}}}$" if m == 1 else rf"${m}\times10^{{{e}}}$"


def fix_log_ticks(fig):
    """Readable log axes: no minor labels; for axes spanning less than about
    1.3 decades, major ticks at 1, 2, 5 x 10^n."""
    for ax in fig.axes:
        for axis, scale, lim, is_y in ((ax.yaxis, ax.get_yscale(), ax.get_ylim(), True),
                                       (ax.xaxis, ax.get_xscale(), ax.get_xlim(), False)):
            if scale != "log" or (is_y and getattr(ax, "_y_units", False)):
                continue
            lo, hi = sorted(lim)
            if lo <= 0:
                continue
            axis.set_minor_formatter(ticker.NullFormatter())
            if is_y and np.log10(hi / lo) < 1.8:
                axis.set_major_locator(ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
                axis.set_major_formatter(ticker.FuncFormatter(_sci_label))


def log_y_units(ax, label):
    """Compact log y axis: for axes spanning less than about 1.8 decades,
    ticks at 1, 2, 5 x 10^n labelled as plain numbers in units of 10^e, with
    the unit in the axis label ("label / 10^e"). Avoids wide "5 x 10^-3" tick
    labels that squeeze the panels. Call after the limits are final."""
    lo, hi = sorted(ax.get_ylim())
    if lo <= 0 or np.log10(hi / lo) >= 1.8:
        ax.set_ylabel(label)
        return
    ticks = [m * 10.0 ** k for k in range(int(np.floor(np.log10(lo))) - 1,
                                          int(np.ceil(np.log10(hi))) + 1)
             for m in (1, 2, 5)]
    ticks = [t for t in ticks if lo * (1 - 1e-9) <= t <= hi * (1 + 1e-9)]
    e = int(np.floor(np.log10(ticks[0]) + 1e-9))
    ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, pos: f"{v / 10 ** e:g}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_ylim(lo, hi)
    ax._y_units = True
    lines = label.split("\n")
    lines[-1] += rf" $/\,10^{{{e}}}$"
    ax.set_ylabel("\n".join(lines))


def save(fig, out, name):
    fix_log_ticks(fig)
    path = os.path.join(out, name + ".pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {path}")


def panel_label(ax, s, x=0.03, y=0.96, ha="left", va="top", **kw):
    kw.setdefault("bbox", dict(boxstyle="square,pad=0.12", fc="w", ec="none", alpha=0.85))
    return ax.text(x, y, f"({s})", transform=ax.transAxes, ha=ha, va=va, fontsize=8,
                   zorder=10, **kw)


def fmt(a):
    return " ".join("%.2e" % v for v in np.ravel(a))


def res_to_int(label):
    label = label.lower()
    return int(float(label[:-1]) * 1000) if label.endswith("k") else int(label)


def fit_powerlaw(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0)
    p, c = np.polyfit(np.log10(x[ok]), np.log10(y[ok]), 1)
    return 10 ** c, -p


def sci_tex(v, digits=1):
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    return rf"{m:.{digits}f}\times10^{{{e}}}"


# =============================================================================
# Error measures (as in neopic_error_tools.py)
# =============================================================================
def load(f):
    with np.load(f, allow_pickle=False) as d:
        return {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files}


def err(rec, q):
    if q == "E":
        num, ref = rec["E_num"].sum(axis=1), rec["E_ref"].sum(axis=1)
        return num / ref.max()
    if q == "v":
        return rec["v_num"].sum(axis=1) / rec["v_ref"].sum(axis=1)
    if q == "x":
        n, d = int(rec["N"]), rec["x_num"].shape[1]
        return rec["x_num"].sum(axis=1) / (n * d * float(rec["L"]))
    raise ValueError(q)


def tmean(y, sl=slice(None)):
    y = np.asarray(y)[sl]
    return float(np.mean(y[np.isfinite(y)]))


def ylog(ax):
    ax.set_yscale("log")
    ax.grid(True, which="major", alpha=0.4)


# =============================================================================
# 2D weak Landau: teacher forcing and in-loop scaling
# =============================================================================
def fig_teacher_forcing(data, out):
    raw = os.path.join(data, "teacher_forcing", "raw")
    M = np.full((len(TRAIN_RES), len(EVAL_RES)), np.nan)
    for i, tr in enumerate(TRAIN_RES):
        for j, ev in enumerate(EVAL_RES):
            f = os.path.join(raw, f"tf_train{tr}_eval{ev}.npz")
            if os.path.exists(f):
                M[i, j] = tmean(err(load(f), "E"))
    n_ev = np.array([res_to_int(e) for e in EVAL_RES])
    diag = np.array([M[i, EVAL_RES.index(tr)] for i, tr in enumerate(TRAIN_RES)])
    n_tr = np.array([res_to_int(t) for t in TRAIN_RES])
    C, p = fit_powerlaw(n_tr, diag)
    say(f"[teacher forcing] diagonal fit e_E ~ N^-{p:.2f}; diag = {np.round(diag*1e3, 2)} e-3")
    say(f"[teacher forcing] row 800k vs eval: {np.round(M[-1]*1e3, 2)} e-3; "
        f"col 1600k vs train: {np.round(M[:, -1]*1e3, 2)} e-3")
    say(f"[teacher forcing] eval 50k: {np.round(M[:, 0]*1e3, 2)} e-3")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 2.15),
                                 gridspec_kw=dict(width_ratios=[1.1, 1.0]))
    im = a1.imshow(M * 1e3, origin="lower", aspect="auto", cmap="viridis",
                   norm=LogNorm(vmin=np.nanmin(M) * 1e3, vmax=np.nanmax(M) * 1e3))
    a1.set_xticks(range(len(EVAL_RES)), EVAL_RES, rotation=0)
    a1.set_yticks(range(len(TRAIN_RES)), TRAIN_RES)
    a1.tick_params(axis="x", labelsize=6.5)
    a1.grid(False)
    a1.set_xlabel(r"inference $N_p$")
    a1.set_ylabel(r"training $N_{\mathrm{tr}}$")
    lo, hi = np.log(np.nanmin(M)), np.log(np.nanmax(M))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            light = (np.log(v) - lo) / (hi - lo) > 0.55
            a1.text(j, i, f"{v*1e3:.2f}", ha="center", va="center", fontsize=6,
                    color="k" if light else "w",
                    fontweight="bold" if TRAIN_RES[i] == EVAL_RES[j] else None)
            if TRAIN_RES[i] == EVAL_RES[j]:
                # cmr10 has no bold weight: outline the diagonal cells instead
                a1.add_patch(matplotlib.patches.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.4,
                    ec="k" if light else "w", zorder=4))
    a1.set_title(r"(a) $\langle e_E\rangle_t$ in units of $10^{-3}$", fontsize=7.8, pad=3)

    for i, tr in enumerate(TRAIN_RES):
        a2.plot(n_ev, M[i], "-o", color=TRAIN_COLORS[tr], lw=1.2, ms=3,
                label=rf"$N_{{\mathrm{{tr}}}}=${tr}")
    a2.plot(n_tr, diag, "k*", ms=6.5, zorder=5, label=r"$N_p=N_{\mathrm{tr}}$")
    xx = np.logspace(np.log10(n_tr[0]), np.log10(n_tr[-1]), 50)
    a2.plot(xx, C * xx ** -p, "k--", lw=1.0, label=rf"fit $N^{{-{p:.2f}}}$")
    a2.set_xscale("log")
    ylog(a2)
    a2.set_xlabel(r"inference $N_p$")
    a2.set_ylabel(r"$\langle e_E\rangle_t$")
    a2.legend(loc="upper right", ncol=2, fontsize=6.3, handlelength=1.6)
    a2.set_ylim(top=a2.get_ylim()[1] * 2.2)
    a2.set_title("(b) error against inference $N_p$", fontsize=7.8, pad=3)
    save(fig, out, "fig_tf_scaling")
    return M


def inloop_matrix(data, ref):
    out = {q: np.full((len(TRAIN_RES), len(EVAL_RES)), np.nan) for q in "Exv"}
    recs = {}
    for i, tr in enumerate(TRAIN_RES):
        for j, ev in enumerate(EVAL_RES):
            f = os.path.join(data, "in_loop", "raw", "scaling", ref, f"{tr}_eval{ev}.npz")
            if os.path.exists(f):
                rec = load(f)
                recs[tr, ev] = rec
                for q in "Exv":
                    out[q][i, j] = tmean(err(rec, q))
    return out, recs


def fig_inloop_scaling(data, out):
    n_ev = np.array([res_to_int(e) for e in EVAL_RES])
    n_tr = np.array([res_to_int(t) for t in TRAIN_RES])
    fig, axes = plt.subplots(2, 3, figsize=(TEXTW, 3.35), sharex=True)
    for r, ref in enumerate(("cic", "hifi")):
        M, _ = inloop_matrix(data, ref)
        for c, q in enumerate("Exv"):
            ax = axes[r, c]
            for i, tr in enumerate(TRAIN_RES):
                ax.plot(n_ev, M[q][i], "-o", color=TRAIN_COLORS[tr], lw=1.1, ms=2.8,
                        label=rf"$N_{{\mathrm{{tr}}}}=${tr}")
            diag = np.array([M[q][i, EVAL_RES.index(tr)] for i, tr in enumerate(TRAIN_RES)])
            ax.plot(n_tr, diag, "k*", ms=6, zorder=5,
                    label=r"$N_p=N_{\mathrm{tr}}$" if c == 0 else None)
            fit = None
            if ref == "cic" and q == "E":
                fit = (n_tr, diag)
            if ref == "hifi":
                fit = (n_ev, M[q][-1])
            if fit is not None:
                C, p = fit_powerlaw(*fit)
                xx = np.logspace(np.log10(fit[0][0]), np.log10(fit[0][-1]), 50)
                ax.plot(xx, C * xx ** -p, "k--", lw=1.0)
                ax.text(0.97, 0.95, rf"$\propto N^{{-{p:.2f}}}$", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7.5)
                say(f"[in-loop {ref}] {q}: fit exponent {p:.3f}")
            say(f"[in-loop {ref}] {q} diagonal: {fmt(diag)}")
            say(f"[in-loop {ref}] {q} at eval 1600k per training: "
                f"{fmt(M[q][:, -1])}")
            say(f"[in-loop {ref}] {q} at eval 50k per training: "
                f"{fmt(M[q][:, 0])}")
            ax.set_xscale("log")
            ylog(ax)
            if r == 1:
                ax.set_xlabel(r"inference $N_p$")
            if r == 0:
                ax.set_title(Q_NAME[q], fontsize=7.8, pad=2)
            yl = r"$\langle$" + Q_LABEL[q] + r"$\rangle_t$"
            if c == 0:
                yl = ("vs. CIC teacher\n" if r == 0 else "vs. high-fidelity PIF\n") + yl
            ax.set_xticks([1e5, 1e6])
            log_y_units(ax, yl)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=6, fontsize=6.8, frameon=False,
               handlelength=1.6, columnspacing=0.8)
    for k, ax in enumerate(axes.flat):
        panel_label(ax, "abcdef"[k], x=0.04, y=0.05, va="bottom")
    save(fig, out, "fig_inloop_scaling")


def fig_inloop_history(data, out, dt=0.05):
    _, recs = inloop_matrix(data, "cic")
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 1.85), sharex=True)
    for c, q in enumerate("Exv"):
        ax = axes[c]
        for tr in TRAIN_RES:
            rec = recs.get((tr, "1600k"))
            if rec is None:
                continue
            y = err(rec, q)
            ax.plot(np.arange(len(y)) * dt, y, color=TRAIN_COLORS[tr], lw=1.0,
                    label=rf"$N_{{\mathrm{{tr}}}}=${tr}")
        ylog(ax)
        ax.set_xlabel(TIME)
        ax.set_xlim(0, 20)
        log_y_units(ax, Q_LABEL[q])
        if c == 0:
            panel_label(ax, "a", x=0.96, y=0.96, ha="right")
        else:
            panel_label(ax, "bc"[c - 1], x=0.96, y=0.05, ha="right", va="bottom")
        ax.set_xlim(0, 20)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=5, fontsize=6.8, frameon=False,
               handlelength=1.6)
    save(fig, out, "fig_inloop_history")


def fig_generalization(data, out):
    base = os.path.join(data, "in_loop", "raw")
    ks, vals = [], {q: [] for q in "Exv"}
    for f in sorted(glob.glob(os.path.join(base, "wavenumbers", "cic", "eval_k*_1600k.npz"))):
        k = float(re.search(r"eval_k(\d+p\d+)", f).group(1).replace("p", "."))
        rec = load(f)
        ks.append(k)
        for q in "Exv":
            vals[q].append(tmean(err(rec, q)))
    o = np.argsort(ks)
    ks = np.array(ks)[o]
    for q in "Exv":
        vals[q] = np.array(vals[q])[o]
        say(f"[wavenumbers] {q}: " + ", ".join(f"k={k}: {v:.2e}" for k, v in zip(ks, vals[q])))

    cases = ["weakLandau", "strongLandau", "tsi", "bti"]
    mini = {}
    for c in cases:
        f = os.path.join(base, "miniapps", "cic", f"{c}.npz")
        if os.path.exists(f):
            rec = load(f)
            mini[c] = {q: err(rec, q) for q in "Exv"}
            say(f"[Landau model on {c}] " + ", ".join(
                f"{q}: mean {tmean(mini[c][q]):.2e} median {np.median(mini[c][q]):.2e}"
                for q in "Exv"))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 1.9))
    for q, mk, col in (("E", "o", "tab:blue"), ("x", "s", "tab:green"), ("v", "^", "tab:red")):
        a1.plot(ks, vals[q], "-" + mk, color=col, ms=3.5, lw=1.3,
                label=r"$\langle$" + Q_LABEL[q] + r"$\rangle_t$")
    a1.axvline(0.5, **TRAIN_LINE)
    a1.text(0.52, 0.97, "training $k$", transform=a1.get_xaxis_transform(), fontsize=6.5,
            va="top", color="0.35")
    ylog(a1)
    a1.set_xlabel("wave number $k$")
    a1.set_ylabel("time-averaged error")
    a1.legend(loc="upper right", fontsize=6.5)
    panel_label(a1, "a", y=0.06, va="bottom")

    w = 0.26
    xs = np.arange(len(mini))
    for k, (q, col) in enumerate((("E", "tab:blue"), ("x", "tab:green"), ("v", "tab:red"))):
        means = [tmean(mini[c][q]) for c in mini]
        meds = [np.median(mini[c][q]) for c in mini]
        a2.bar(xs + (k - 1) * w, means, w, color=col, alpha=0.85,
               label=r"$\langle$" + Q_LABEL[q] + r"$\rangle_t$")
        a2.plot(xs + (k - 1) * w, meds, "_", color="k", ms=6, mew=1.2,
                label="median" if k == 0 else None)
    short = {"weakLandau": "Weak\nLandau", "strongLandau": "Strong\nLandau",
             "tsi": "Two-\nstream", "bti": "Bump-\non-tail"}
    a2.set_xticks(xs, [short[c] for c in mini], fontsize=6.8)
    ylog(a2)
    a2.grid(False, axis="x")
    a2.set_ylabel("time-averaged error")
    a2.legend(loc="upper left", fontsize=6.2, ncol=2, handlelength=1.2, columnspacing=0.6)
    a2.set_ylim(top=a2.get_ylim()[1] * 8)
    panel_label(a2, "b", x=0.97, y=0.97, ha="right")
    save(fig, out, "fig_generalization")


# =============================================================================
# 2D multi-app model
# =============================================================================
CASES2D = [("weakLandau", "pif"), ("strongLandau", "pif"), ("tsi", "pic"),
           ("bti", "pic"), ("cyclotron", "bh")]
CASE_STYLE = {"weakLandau": "-", "strongLandau": "--", "tsi": "-", "bti": "--",
              "cyclotron": "-"}
DT2D = {"weakLandau": 0.05, "strongLandau": 0.05, "tsi": 0.05, "bti": 0.05, "cyclotron": 0.01}
TRAIN_STEPS = 600


def fig_multiapp2d_errors(data, out):
    base = os.path.join(data, "2D_mini_apps_results", "ml_in_loop_analysis_final",
                        "Np_1million", "raw")
    fig = plt.figure(figsize=(TEXTW, 3.25))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95])
    top = [fig.add_subplot(gs[0, k]) for k in range(3)]
    bot = [fig.add_subplot(gs[1, k]) for k in range(3)]
    present = []
    bars = {q: {"train": [], "ext": []} for q in "Exv"}
    for case, ref in CASES2D:
        f = os.path.join(base, f"{case}.npz")
        if not os.path.exists(f):
            continue
        rec = load(f)
        present.append((case, ref))
        for k, q in enumerate("Exv"):
            y = err(rec, q)
            t = np.arange(len(y)) / TRAIN_STEPS
            top[k].plot(t, y, CASE_STYLE[case], color=METHOD_COLORS[ref], lw=1.1)
            tr, ex = tmean(y, slice(0, TRAIN_STEPS)), tmean(y, slice(TRAIN_STEPS, None))
            bars[q]["train"].append(tr)
            bars[q]["ext"].append(ex)
            say(f"[2D multi-app {case}] {q}: train {tr:.2e}, extrapolation {ex:.2e}, ratio {ex/tr:.1f}")
    for k, q in enumerate("Exv"):
        ax = top[k]
        ylog(ax)
        ax.axvline(1.0, **TRAIN_LINE)
        ax.set_xlim(0, 2)
        ax.set_xlabel(r"$t/T_{\mathrm{train}}$")
        ax.set_ylabel(Q_LABEL[q])
        panel_label(ax, "abc"[k], x=0.04, y=0.96)
        ax = bot[k]
        xs = np.arange(len(present))
        cols = [METHOD_COLORS[r] for _, r in present]
        ax.bar(xs - 0.2, bars[q]["train"], 0.4, color=cols, edgecolor="k", lw=0.4)
        ax.bar(xs + 0.2, bars[q]["ext"], 0.4, color=cols, edgecolor="k", lw=0.4,
               hatch="////", alpha=0.75)
        short = {"weakLandau": "weak L.", "strongLandau": "strong L.", "tsi": "two-str.",
                 "bti": "bump-tail", "cyclotron": "cyclotron"}
        ax.set_xticks(xs, [short[c] for c, _ in present], fontsize=6.3, rotation=40,
                      ha="right", rotation_mode="anchor")
        ylog(ax)
        ax.grid(False, axis="x")
        ax.set_ylabel(r"$\langle$" + Q_LABEL[q] + r"$\rangle_t$")
        panel_label(ax, "def"[k], x=0.04, y=0.96)
    h = [Line2D([], [], color=METHOD_COLORS[r], ls=CASE_STYLE[c], lw=1.3,
                label=f"{CASE_LABELS[c]} ({METHOD_NAMES[r]})") for c, r in present]
    h += [Line2D([], [], **TRAIN_LINE, label="end of training")]
    h += [Patch(facecolor="w", edgecolor="k", lw=0.5, label=r"$t\leq T_{\mathrm{train}}$"),
          Patch(facecolor="w", edgecolor="k", lw=0.5, hatch="////",
                label=r"$t>T_{\mathrm{train}}$")]
    fig.legend(handles=h, loc="outside upper center", ncol=4, fontsize=6.6, frameon=False,
               handlelength=2.0, columnspacing=0.9)
    save(fig, out, "fig_multiapp2d_errors")


def diag_path(data, dim, case, ref, which, model=None):
    if dim == 2:
        sub = (os.path.join(case, "with_snapshots_additional_diagnostics")
               if case == "cyclotron" else case)
        root = os.path.join(data, "2D_mini_apps_results", sub, "diagnostics")
        n = 1000000
    else:
        root = os.path.join(data, "3D_mini_app_results", f"{model}_mini_apps_model", case,
                            "diagnostics")
        n = 163840
    return os.path.join(root, f"{which}_{case}_{ref}_N{n}_run1.npz")


def tgrid(d):
    return np.arange(len(d["energy"])) * float(d["dt"])


FIELD_LW_REF, FIELD_LW_PRED = 1.5, 0.9


def field_components(case, dim):
    """(component key, line style, width factor) in drawing order, the same for
    every mini-app: last dimension (the growing one in the instabilities)
    solid, x dashed and, in 3D, y dotted."""
    comps = ["Ex", "Ey", "Ez"][:dim]
    rest = {"Ex": "--", "Ey": ":"}
    return [(comps[-1], "-", 1.0)] + [(c, rest[c], 0.8) for c in comps[:-1]]


def fit_component(case, dim):
    """Component used for the fitted rates: the growing one for the
    instabilities, W_x for Landau damping."""
    return ["Ex", "Ey", "Ez"][dim - 1] if case in ("tsi", "bti") else "Ex"


def theory_lines(ax, case, t, W, kc, dim=2):
    k_th = 0.21 if case == "bti" else 0.5
    if case not in THEORY or abs(kc - k_th) > 1e-6:
        return []
    if dim == 3 and case == "bti":     # linear phase hidden below the noise level
        return []
    out = []
    for k, th in enumerate(THEORY[case]):
        i = int(np.argmin(np.abs(t - th["anchor"])))
        span = 9.0 if th["rate"] < 0 else 8.0
        tt = np.linspace(max(t[0], th["anchor"] - 2.5), th["anchor"] + span, 50)
        st = dict(THEORY_STYLE)
        if k == 1:
            st["linestyle"] = (0, (4, 1.5, 1, 1.5, 1, 1.5))
        h, = ax.plot(tt, W[i] * np.exp(th["rate"] * (tt - t[i])), **st, zorder=6)
        out.append((h, th["label"]))
    return out


FIT_WINDOWS = {(2, "weakLandau"): (1.0, 15.0), (3, "weakLandau"): (0.5, 9.0),
               (2, "tsi"): (4.0, 16.0), (3, "tsi"): (4.0, 14.0),
               (2, "bti"): (3.0, 12.0), (3, "bti"): (10.0, 25.0)}


def growth_fit(t, W, case, dim=2):
    """Exponential rate of W fitted to its local maxima in a fixed window
    (FIT_WINDOWS), and the time and value of the first saturation peak
    (maximum of W for t < 40) for the instabilities."""
    lw = np.log(np.maximum(W, 1e-300))
    win = FIT_WINDOWS.get((dim, case))
    if win is None:
        return np.nan, np.nan, np.nan
    idx = np.where((t >= win[0]) & (t <= win[1]))[0]
    pk = [i for i in idx[1:-1] if lw[i] >= lw[i - 1] and lw[i] >= lw[i + 1]]
    if len(pk) >= 3:
        rate = np.polyfit(t[pk], lw[pk], 1)[0]
    else:                              # smooth (non-oscillating) growth: all points
        rate = np.polyfit(t[idx], lw[idx], 1)[0] if len(idx) >= 5 else np.nan
    if case in ("tsi", "bti"):
        m = t < 40
        ip = int(np.argmax(np.where(m, W, -np.inf)))
        return rate, t[ip], W[ip]
    return rate, np.nan, np.nan


def _old_growth_fit(t, W, case):
    lw = np.log(np.maximum(W, 1e-300))
    if case in ("tsi", "bti"):
        i0 = int(np.argmin(np.abs(t - 2.0)))
        ip = i0 + int(np.argmax(lw[i0:int(len(t) * 0.6)]))
        base = np.min(lw[i0:ip + 1])
        ib = i0 + int(np.argmin(lw[i0:ip + 1]))
        lo, hi = base + 0.25 * (lw[ip] - base), base + 0.75 * (lw[ip] - base)
        sel = np.arange(ib, ip + 1)
        sel = sel[(lw[sel] >= lo) & (lw[sel] <= hi)]
        if len(sel) < 5:
            return np.nan, t[ip], W[ip]
        rate = np.polyfit(t[sel], lw[sel], 1)[0]
        return rate, t[ip], W[ip]
    if case == "weakLandau":
        m = (t > 1) & (t < 15)
        idx = np.where(m)[0]
        pk = [i for i in idx[1:-1] if lw[i] >= lw[i - 1] and lw[i] >= lw[i + 1]]
        if len(pk) < 3:
            return np.nan, np.nan, np.nan
        return np.polyfit(t[pk], lw[pk], 1)[0], np.nan, np.nan
    return np.nan, np.nan, np.nan


def draw_field_panel(ax, case, dim, sources, t_train, kc):  # noqa: C901
    """sources: list of (record, colour, lw)."""
    for d, col, lw in sources:
        t = tgrid(d)
        for comp, ls, wf in field_components(case, dim):
            if comp in d:
                ax.plot(t, d[comp], ls, color=col, lw=lw * wf)
    ref = sources[0][0]
    comp0 = field_components(case, dim)[0][0]
    th = theory_lines(ax, case, tgrid(ref), ref[comp0], kc, dim)
    if t_train is not None:
        ax.axvline(t_train, **TRAIN_LINE)
    ylog(ax)
    ax.set_xlim(0, tgrid(ref)[-1])
    return th


def fig_field2d(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 3.3), sharex=True)
    table = []
    for k, (case, ref) in enumerate(CASES2D[:4]):
        ax = axes.flat[k]
        p, r = load(diag_path(data, 2, case, ref, "pred")), load(diag_path(data, 2, case, ref, "ref"))
        th = draw_field_panel(ax, case, 2, [(r, METHOD_COLORS[ref], FIELD_LW_REF),
                                            (p, METHOD_COLORS["neopic"], FIELD_LW_PRED)],
                              r.get("t_train", 30.0), float(r["kc"]))
        comp = fit_component(case, 2)
        for name, d in (("ref", r), ("NEOPIC", p)):
            rate, tp, Wp = growth_fit(tgrid(d), d[comp], case, 2)
            table.append((2, case, name, rate, tp, Wp))
            say(f"[2D field {case}] {name}: fitted rate {rate:.4f}, peak t {tp:.2f}, W_peak {Wp:.3e}")
        ax.set_title(f"({'abcd'[k]}) {CASE_LABELS[case]} ({SHORT[ref]} teacher)",
                     fontsize=7.8, pad=2)
        if k >= 2:
            ax.set_xlabel(TIME)
        ax.set_ylabel(r"$W_i=\int E_i^2\,d\mathbf{x}$" if k % 2 == 0 else "")
        if th:
            ax.legend(handles=[h for h, _ in th], labels=[l for _, l in th], loc="lower right"
                      if case != "weakLandau" else "upper right", fontsize=6.2)
    h = [Line2D([], [], color="k", lw=1.0, ls="-", label=r"$W_y$"),
         Line2D([], [], color="k", lw=0.8, ls="--", label=r"$W_x$"),
         Line2D([], [], color=METHOD_COLORS["pif"], lw=FIELD_LW_REF, label="PIF"),
         Line2D([], [], color=METHOD_COLORS["pic"], lw=FIELD_LW_REF, label="PIC"),
         Line2D([], [], color=METHOD_COLORS["neopic"], lw=FIELD_LW_PRED, label="NEOPIC"),
         Line2D([], [], **TRAIN_LINE, label="end of training")]
    fig.legend(handles=h, loc="outside upper center", ncol=6, fontsize=6.8, frameon=False,
               handlelength=2.2, columnspacing=1.0)
    save(fig, out, "fig_multiapp2d_field")
    return table


def rel_change(y):
    y = np.asarray(y, float)
    return np.maximum(np.abs(y - y[0]) / np.abs(y[0]), np.finfo(float).eps)


def fig_conservation2d(data, out):
    fig, axes = plt.subplots(2, 3, figsize=(TEXTW, 3.1), sharex=False)
    rows = []
    for k, (case, ref) in enumerate(CASES2D):
        ax = axes.flat[k]
        p, r = load(diag_path(data, 2, case, ref, "pred")), load(diag_path(data, 2, case, ref, "ref"))
        second = "Lcan" if case == "cyclotron" else "momentum"
        for d, col, lw, name in ((r, METHOD_COLORS[ref], LW_REF, METHOD_NAMES[ref]),
                                 (p, METHOD_COLORS["neopic"], LW_PRED, "NEOPIC")):
            t = tgrid(d)
            ax.plot(t, rel_change(d["energy"]), "-", color=col, lw=lw * 0.8)
            if second in d:
                ax.plot(t, rel_change(d[second]), "--", color=col, lw=lw * 0.7)
            nt = int(round(float(d.get("t_train", 30.0)) / float(d["dt"])))
            e = rel_change(d["energy"])
            m2 = rel_change(d[second]) if second in d else np.full_like(e, np.nan)
            rows.append((case, name, e[:nt].max(), e[nt:].max(), np.nanmax(m2[:nt]), np.nanmax(m2[nt:])))
            say(f"[2D conservation {case}] {name}: max dE/E train {e[:nt].max():.2e} extrap "
                f"{e[nt:].max():.2e}; max d{second} train {np.nanmax(m2[:nt]):.2e} extrap {np.nanmax(m2[nt:]):.2e}")
        ax.axvline(float(r.get("t_train", 30.0)), **TRAIN_LINE)
        ylog(ax)
        ax.set_xlim(0, tgrid(r)[-1])
        lo = min(1e-8, ax.get_ylim()[0])
        ax.set_ylim(max(lo, 1e-9), None)
        ax.set_title(f"({'abcde'[k]}) {CASE_LABELS[case]} ({SHORT[ref]})", fontsize=7.8, pad=2)
        ax.set_xlabel(TIME, labelpad=1)
        if k % 3 == 0:
            ax.set_ylabel("relative change")
    ax = axes.flat[5]
    ax.axis("off")
    h = [Line2D([], [], color="k", lw=1.3, ls="-", label=r"energy $|\mathcal{E}-\mathcal{E}_0|/|\mathcal{E}_0|$"),
         Line2D([], [], color="k", lw=1.0, ls="--", label=r"momentum $|P-P_0|/|P_0|$" "\n" r"(cyclotron: $L_{\mathrm{can}}$)")]
    h += [Line2D([], [], color=METHOD_COLORS[m], lw=lw, label=METHOD_NAMES[m])
          for m, lw in (("pif", LW_REF), ("pic", LW_REF), ("bh", LW_REF), ("neopic", LW_PRED))]
    h += [Line2D([], [], **TRAIN_LINE, label="end of training")]
    ax.legend(handles=h, loc="center", fontsize=6.8, frameon=False)
    save(fig, out, "fig_multiapp2d_conservation")
    return rows


# =============================================================================
# Cyclotron
# =============================================================================
def snap(data, method, it):
    f = os.path.join(data, "2D_mini_apps_results", "cyclotron",
                     "with_snapshots_additional_diagnostics", "snapshots",
                     f"snap_{method}_{it}_run1.npz")
    return load(f) if os.path.exists(f) else None


def snap_time(rec):
    t, it = float(rec["t"]), int(rec["it"])
    dt = t / it if it else 0.0
    d = int(np.ceil(-np.log10(dt) - 1e-9)) if 0 < dt < 1 else 0
    return f"{t:.{d}f}".rstrip("0").rstrip(".") if d > 0 else f"{t:.0f}"


def fig_cyclotron_snapshots(data, out, steps=(0, 400, 800, 1198), zoom=0.3, quantity="rho"):
    fig, axes = plt.subplots(2, len(steps), figsize=(TEXTW, 2.3), sharex=True, sharey=True)
    im = None
    for r, m in enumerate(("bh", "neopic")):
        for c, it in enumerate(steps):
            ax = axes[r, c]
            rec = snap(data, m, it)
            ax.grid(False)
            if rec is None:
                ax.axis("off")
                continue
            ext = float(rec["extent"])
            cnt = rec["counts"].astype(float)
            nb = cnt.shape[0]
            if quantity == "rho":
                arr = np.where(cnt > 0, cnt / (float(rec["nParticle"]) * (2 * ext / nb) ** 2), np.nan)
                norm, cmap, lab = LogNorm(1, 200), "inferno", r"$n/N_p$"
            else:
                arr = np.where(cnt > 0, np.maximum(rec["dE"], 1e-3), np.nan)
                norm, cmap, lab = LogNorm(1e-3, 1), "viridis", r"$|E-E_{\mathrm{PIC}}|/\max|E_{\mathrm{PIC}}|$"
            cm = matplotlib.colormaps[cmap].copy()
            cm.set_bad("white")
            im = ax.imshow(arr.T, origin="lower", extent=[-ext, ext, -ext, ext], cmap=cm,
                           norm=norm, interpolation="nearest", rasterized=True)
            ax.set_xlim(-zoom, zoom)
            ax.set_ylim(-zoom, zoom)
            ax.set_xticks([-0.2, 0, 0.2])
            ax.set_yticks([-0.2, 0, 0.2])
            ax.tick_params(labelsize=6.5)
            if r == 0:
                ext_lab = " (extrap.)" if float(rec["t"]) > 6.0 else ""
                ax.set_title(rf"$t\,\omega_p={snap_time(rec)}${ext_lab}", fontsize=7.5, pad=2)
            if c == 0:
                ax.set_ylabel(f"{METHOD_NAMES[m]}\n$y$", fontsize=7.5)
            if r == 1:
                ax.set_xlabel("$x$", fontsize=7.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01, extend="neither")
    cb.set_label(lab, fontsize=7.5)
    cb.ax.tick_params(labelsize=6.5)
    save(fig, out, f"fig_cyclotron_{quantity}")


def spiral_m2(rec, rmax, dr=0.005):
    c = rec["counts"].astype(float)
    ext = float(rec["extent"])
    nb = c.shape[0]
    xc = (np.arange(nb) + 0.5) / nb * 2 * ext - ext
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    w = c / c.sum()
    X, Y = X - (w * X).sum(), Y - (w * Y).sum()
    R, T = np.hypot(X, Y), np.arctan2(Y, X)
    edges = np.arange(0, rmax + dr, dr)
    rc = 0.5 * (edges[1:] + edges[:-1])
    idx = np.digitize(R.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(rc))
    cw, ii, tt = c.ravel()[ok], idx[ok], T.ravel()[ok]
    A2 = (np.bincount(ii, cw * np.cos(2 * tt), len(rc))
          - 1j * np.bincount(ii, cw * np.sin(2 * tt), len(rc)))
    return rc, np.unwrap(-np.angle(A2)) / 2


def winding(rec, r_in=0.09, r_out=0.29):
    rc, phi = spiral_m2(rec, r_out + 0.01)
    sel = (rc >= r_in) & (rc <= r_out)
    p = np.unwrap(2 * phi[sel]) / 2
    return (p[-1] - p[0]) / (2 * np.pi), rc[sel], p


def fig_cyclotron_diagnostics(data, out):
    p = load(diag_path(data, 2, "cyclotron", "bh", "pred"))
    r = load(diag_path(data, 2, "cyclotron", "bh", "ref"))
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 1.75))
    ax = axes[0]
    for d, col, lw in ((r, METHOD_COLORS["bh"], LW_REF), (p, METHOD_COLORS["neopic"], LW_PRED)):
        ax.plot(tgrid(d), d["EerrPIC"], color=col, lw=lw * 0.8)
    ax.axvline(6.0, **TRAIN_LINE)
    ylog(ax)
    ax.set_xlabel(TIME)
    ax.set_ylabel(r"$\|E-E_{\mathrm{PIC}}\|_2/\|E_{\mathrm{PIC}}\|_2$")
    ax.set_xlim(0, 12)
    panel_label(ax, "a", x=0.04, y=0.96)
    e = p["EerrPIC"]
    say(f"[cyclotron] NEOPIC field error vs PIC: t=0 {e[0]:.3f}, max t<=6 {e[:600].max():.3f}, "
        f"mean t>6 {e[600:].mean():.3f}; BH mean {r['EerrPIC'].mean():.4f}")
    steps = sorted({int(re.search(r"_(\d+)_run", os.path.basename(f)).group(1)) for f in glob.glob(
        os.path.join(data, "2D_mini_apps_results", "cyclotron",
                     "with_snapshots_additional_diagnostics", "snapshots", "snap_bh_*_run1.npz"))})
    W = {m: [] for m in ("bh", "neopic")}
    ts = []
    for it in steps:
        rb, rn = snap(data, "bh", it), snap(data, "neopic", it)
        if rb is None or rn is None:
            continue
        ts.append(float(rb["t"]))
        W["bh"].append(abs(winding(rb)[0]))
        W["neopic"].append(abs(winding(rn)[0]))
    ax = axes[1]
    for m, lw in (("bh", LW_REF), ("neopic", LW_PRED)):
        ax.plot(ts, W[m], "-o", color=METHOD_COLORS[m], lw=lw * 0.8, ms=2.5)
    ax.axvline(6.0, **TRAIN_LINE)
    ax.set_xlabel(TIME)
    ax.set_ylabel("winding [turns]")
    ax.set_xlim(0, 12)
    panel_label(ax, "b", x=0.04, y=0.96)
    say("[cyclotron] winding (t, BH, NEOPIC): " + "; ".join(
        f"{t:.2f}: {a:.3f} {b:.3f}" for t, a, b in zip(ts, W["bh"], W["neopic"])))
    ax = axes[2]
    for m, lw in (("bh", LW_REF), ("neopic", LW_PRED)):
        rec = snap(data, m, steps[-1])
        _, rr, ph = winding(rec)
        ax.plot(rr, np.degrees(np.abs(ph - ph[0])), color=METHOD_COLORS[m], lw=lw * 0.8)
    for ri, ro in ((0.09, 0.29), (0.10, 0.25), (0.12, 0.22), (0.14, 0.29)):
        a, b = (abs(winding(snap(data, m, steps[-1]), ri, ro)[0]) for m in ("bh", "neopic"))
        say(f"[cyclotron] winding ratio NEOPIC/BH at t_end for r in [{ri},{ro}]: {b/a:.3f}")
    ax.set_xlabel("$r$")
    ax.set_ylabel(r"$|\varphi(r)-\varphi(r_{\mathrm{in}})|$ [deg]")
    panel_label(ax, "c", x=0.04, y=0.96)
    h = [Line2D([], [], color=METHOD_COLORS["bh"], lw=LW_REF * 0.8, label="Barnes$\\mathrm{–}$Hut"),
         Line2D([], [], color=METHOD_COLORS["neopic"], lw=LW_PRED * 0.8, label="NEOPIC"),
         Line2D([], [], **TRAIN_LINE, label="end of training")]
    axes[2].legend(handles=h, loc="lower right", fontsize=6.2)
    save(fig, out, "fig_cyclotron_diagnostics")


# =============================================================================
# 3D multi-app models (4 and 5 mini-apps)
# =============================================================================
CASES3D = [("weakLandau", "bh"), ("strongLandau", "bh"), ("tsi", "pif"), ("bti", "pif")]


def fig_field3d(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 3.3), sharex=True)
    table = []
    for k, (case, ref) in enumerate(CASES3D):
        ax = axes.flat[k]
        r = load(diag_path(data, 3, case, ref, "ref", 4))
        p4 = load(diag_path(data, 3, case, ref, "pred", 4))
        p5 = load(diag_path(data, 3, case, ref, "pred", 5))
        th = draw_field_panel(ax, case, 3, [(r, METHOD_COLORS[ref], FIELD_LW_REF),
                                            (p4, METHOD_COLORS["neopic4"], FIELD_LW_PRED),
                                            (p5, METHOD_COLORS["neopic5"], FIELD_LW_PRED)],
                              30.0, float(r["kc"]))
        comp = fit_component(case, 3)
        for name, d in (("ref", r), ("NEOPIC-4", p4), ("NEOPIC-5", p5)):
            rate, tp, Wp = growth_fit(tgrid(d), d[comp], case, 3)
            table.append((3, case, name, rate, tp, Wp))
            say(f"[3D field {case}] {name}: fitted rate {rate:.4f}, peak t {tp:.2f}, W_peak {Wp:.3e}")
        for name, d in (("NEOPIC-4", p4), ("NEOPIC-5", p5)):
            for c in ("Ex", "Ey", "Ez"):
                rr = np.abs(np.log(d[c][600:] / r[c][600:]))
                rt = np.abs(np.log(d[c][:600] / r[c][:600]))
                say(f"[3D field {case}] {name} {c}: mean |log(W/W_ref)| train {rt.mean():.3f} extrap {rr.mean():.3f}")
        ax.set_title(f"({'abcd'[k]}) {CASE_LABELS[case]} ({SHORT[ref]} teacher)",
                     fontsize=7.8, pad=2)
        if k >= 2:
            ax.set_xlabel(TIME)
        ax.set_ylabel(r"$W_i=\int E_i^2\,d\mathbf{x}$" if k % 2 == 0 else "")
        if th:
            ax.legend(handles=[h for h, _ in th], labels=[l for _, l in th],
                      loc="lower right" if case != "weakLandau" else "upper right", fontsize=6.2)
    # column-major filling: first row W_z, W_x, W_y, end of training; second row the methods
    h = [Line2D([], [], color="k", lw=1.0, ls="-", label=r"$W_z$"),
         Line2D([], [], color=METHOD_COLORS["bh"], lw=FIELD_LW_REF, label="Barnes$\\mathrm{–}$Hut"),
         Line2D([], [], color="k", lw=0.8, ls="--", label=r"$W_x$"),
         Line2D([], [], color=METHOD_COLORS["pif"], lw=FIELD_LW_REF, label="PIF"),
         Line2D([], [], color="k", lw=0.8, ls=":", label=r"$W_y$"),
         Line2D([], [], color=METHOD_COLORS["neopic4"], lw=FIELD_LW_PRED, label=METHOD_NAMES["neopic4"]),
         Line2D([], [], **TRAIN_LINE, label="end of training"),
         Line2D([], [], color=METHOD_COLORS["neopic5"], lw=FIELD_LW_PRED, label=METHOD_NAMES["neopic5"])]
    fig.legend(handles=h, loc="outside upper center", ncol=4, fontsize=6.6, frameon=False,
               handlelength=2.2, columnspacing=1.0)
    save(fig, out, "fig_multiapp3d_field")
    return table


def fig_noise3d(data, out):
    """Fluctuation (noise) level of the field energy for runs started from the
    same Barnes--Hut initial particles, with both Barnes--Hut and PIF as
    reference, for the two 3D models."""
    base = os.path.join(data, "3D_mini_app_results")
    f = lambda *p: os.path.join(base, *p)
    wl = {"bh": f("4_mini_apps_model", "weakLandau", "diagnostics", "ref_weakLandau_bh_N163840_run1.npz"),
          "pif": f("4_mini_apps_model", "weakLandau", "Reference_PIF", "diagnostics", "ref_weakLandau_pif_N163840_run1.npz"),
          "neopic4": f("4_mini_apps_model", "weakLandau", "diagnostics", "pred_weakLandau_bh_N163840_run1.npz"),
          "neopic5": f("5_mini_apps_model", "weakLandau", "diagnostics", "pred_weakLandau_bh_N163840_run1.npz")}
    bt = {"bh": f("5_mini_apps_model", "bti", "Reference_bh", "diagnostics", "ref_bti_bh_N163840_run1.npz"),
          "pif": f("4_mini_apps_model", "bti", "with_BH_IC", "diagnostics", "ref_bti_pif_N163840_run1.npz"),
          "neopic4": f("4_mini_apps_model", "bti", "with_BH_IC", "diagnostics", "pred_bti_pif_N163840_run1.npz"),
          "neopic5": f("5_mini_apps_model", "bti", "Reference_bh", "diagnostics", "pred_bti_bh_N163840_run1.npz")}
    if not all(os.path.exists(p) for p in list(wl.values()) + list(bt.values())):
        print("fig_noise3d: data missing, skipped")
        return
    wl = {k: load(v) for k, v in wl.items()}
    bt = {k: load(v) for k, v in bt.items()}
    styles = {"bh": (METHOD_COLORS["bh"], FIELD_LW_REF), "pif": (METHOD_COLORS["pif"], FIELD_LW_REF),
              "neopic4": (METHOD_COLORS["neopic4"], FIELD_LW_PRED),
              "neopic5": (METHOD_COLORS["neopic5"], FIELD_LW_PRED)}
    panels = [("(a) weak Landau, $\\frac{1}{3}(W_x+W_y+W_z)$", wl, ("Ex", "Ey", "Ez")),
              ("(b) bump-on-tail, $\\frac{1}{2}(W_x+W_y)$", bt, ("Ex", "Ey")),
              ("(c) bump-on-tail, $W_z$", bt, ("Ez",))]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 1.95))
    for ax, (title, runs, comps) in zip(axes, panels):
        for k in ("pif", "bh", "neopic4", "neopic5"):
            d = runs[k]
            y = np.mean([d[c] for c in comps], axis=0)
            col, lw = styles[k]
            ax.plot(tgrid(d), y, color=col, lw=lw)
        ax.axvline(30.0, **TRAIN_LINE)
        ylog(ax)
        ax.set_xlim(0, 60)
        ax.set_xlabel(TIME)
        ax.set_title(title, fontsize=7.6, pad=2)
    axes[0].set_ylabel("field energy")
    # geometric means of the noise level in time windows, for the text
    def gm(d, comps, a, b):
        t = tgrid(d)
        m = (t >= a) & (t < b)
        return float(np.exp(np.mean(np.log(np.mean([d[c] for c in comps], axis=0)[m]))))
    for k in ("bh", "pif", "neopic4", "neopic5"):
        say(f"[3D noise] weakLandau {k}: floor t in [12,30) {gm(wl[k], ('Ex','Ey','Ez'), 12, 30):.3f}, "
            f"[30,60) {gm(wl[k], ('Ex','Ey','Ez'), 30, 60):.3f}")
        say(f"[3D noise] bti {k}: transverse " + ", ".join(
            f"[{a},{b}) {gm(bt[k], ('Ex','Ey'), a, b):.1f}" for a, b in ((0, 10), (10, 25), (25, 30), (30, 45), (45, 60)))
            + "; Wz " + ", ".join(f"[{a},{b}) {gm(bt[k], ('Ez',), a, b):.1f}" for a, b in ((0, 5), (5, 12), (12, 20))))
    h = [Line2D([], [], color=styles[k][0], lw=styles[k][1], label=METHOD_NAMES[k])
         for k in ("bh", "pif", "neopic4", "neopic5")]
    h += [Line2D([], [], **TRAIN_LINE, label="end of training")]
    fig.legend(handles=h, loc="outside upper center", ncol=5, fontsize=6.6, frameon=False,
               handlelength=2.0, columnspacing=0.9)
    save(fig, out, "fig_multiapp3d_noise")


def conservation3d(data):
    rows = []
    for case, ref in CASES3D + [("penning", "pic")]:
        for model in (4, 5):
            if case == "penning" and model == 4:
                continue
            p = diag_path(data, 3, case, ref, "pred", model)
            if not os.path.exists(p):
                continue
            for name, d in (("ref", load(diag_path(data, 3, case, ref, "ref", model))), (f"NEOPIC-{model}", load(p))):
                if name == "ref" and model == 5 and case != "penning":
                    continue
                e = rel_change(d["energy"])
                m = rel_change(d["momentum"]) if (case != "penning" and "momentum" in d) else np.full_like(e, np.nan)
                rows.append((case, name, e[:600].max(), e[600:].max(), np.nanmax(m[:600]), np.nanmax(m[600:])))
                say(f"[3D conservation {case}] {name}: max dE/E train {e[:600].max():.2e} extrap {e[600:].max():.2e}; "
                    f"max dP/P train {np.nanmax(m[:600]):.2e} extrap {np.nanmax(m[600:]):.2e}")
    return rows


def fig_penning(data, out):
    r = load(diag_path(data, 3, "penning", "pic", "ref", 5))
    p = load(diag_path(data, 3, "penning", "pic", "pred", 5))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 2.05))
    styles = {"Ek": ("--", "kinetic"), "Ep": ("-", r"field $\frac{1}{2}\int|E|^2d\mathbf{x}$"),
              "Eext": ("-.", "external potential")}
    for d, col, lw in ((r, METHOD_COLORS["pic"], LW_REF), (p, METHOD_COLORS["neopic"], LW_PRED)):
        t = tgrid(d)
        for k, (ls, _) in styles.items():
            a1.plot(t, d[k] / 1e3, ls, color=col, lw=lw * 0.75)
        a2.plot(t, rel_change(d["energy"]), "-", color=col, lw=lw * 0.8)
    for ax in (a1, a2):
        ax.axvline(30.0, **TRAIN_LINE)
        ax.set_xlim(0, 60)
        ax.set_xlabel(TIME)
    a1.set_ylabel(r"energy $[10^3]$")
    a1.set_ylim(-5, 22)
    ylog(a2)
    a2.set_ylim(1e-5, 0.3)
    a2.set_ylabel(r"$|\mathcal{E}-\mathcal{E}_0|/|\mathcal{E}_0|$")
    a1.set_title("(a) energy components", fontsize=7.8, pad=2)
    a2.set_title("(b) total energy", fontsize=7.8, pad=2)
    h = [Line2D([], [], color="k", ls=ls, lw=1.0, label=lab) for ls, lab in styles.values()]
    h += [Line2D([], [], color=METHOD_COLORS["pic"], lw=LW_REF * 0.8, label="PIC"),
          Line2D([], [], color=METHOD_COLORS["neopic"], lw=LW_PRED * 0.8, label="NEOPIC (5 mini-apps)"),
          Line2D([], [], **TRAIN_LINE, label="end of training")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, fontsize=6.6, frameon=False,
               handlelength=2.2)
    for name, d in (("PIC", r), ("NEOPIC", p)):
        say(f"[penning] {name}: E0 {d['energy'][0]:.4g}, E(30) {d['energy'][599]:.4g}, E(60) {d['energy'][-1]:.4g}; "
            f"Ek {d['Ek'][[0, 599, -1]]}, W {d['Ep'][[0, 599, -1]]}, Eext {d['Eext'][[0, 599, -1]]}")
    save(fig, out, "fig_penning")


# =============================================================================
# Timings
# =============================================================================
TIMING = {
    2: [("PIC", "production", "timings_PIC_IPPL_2D.txt"),
        ("PIC", "python", "timings_PIC_2D.txt"),
        ("PIF_1em6", "python", "timings_PIF_1em6_2D.txt"),
        ("PIF_1em12", "python", "timings_PIF_1em12_2D.txt"),
        ("NEOPIC_DSE", "python", "timings_NEOPIC_2D.txt"),
        ("NEOPIC_NUFFT", "python", "timings_NEOPIC_NUFFT_2D.txt")],
    3: [("PIC", "production", "timings_PIC_IPPL_3D.txt"),
        ("PIC", "python", "timings_PIC_3D.txt"),
        ("PIF_1em6", "production", "timings_PIF_1em6_IPPL_3D.txt"),
        ("PIF_1em6", "python", "timings_PIF_1em6_3D.txt"),
        ("PIF_1em12", "production", "timings_PIF_1em12_IPPL_3D.txt"),
        ("PIF_1em12", "python", "timings_PIF_1em12_3D.txt"),
        ("BH_0p5", "production", "timings_BH_0p5_3D.txt"),
        ("NEOPIC_DSE", "python", "timings_NEOPIC_3D.txt"),
        ("NEOPIC_NUFFT", "python", "timings_NEOPIC_NUFFT_3D.txt")],
}
T_COLORS = {"PIC": "tab:blue", "PIF_1em6": "tab:orange", "PIF_1em12": "tab:green",
            "NEOPIC_DSE": "tab:red", "NEOPIC_NUFFT": "tab:brown", "BH_0p5": "tab:gray"}
T_LABELS = {"PIC": "PIC", "PIF_1em6": r"PIF ($\varepsilon=10^{-6}$)",
            "PIF_1em12": r"PIF ($\varepsilon=10^{-12}$)", "NEOPIC_DSE": "NEOPIC (direct)",
            "NEOPIC_NUFFT": "NEOPIC (NUFFT)", "BH_0p5": r"Barnes$\mathrm{–}$Hut ($\vartheta=0.5$)"}
T_MARKERS = {"PIC": "o", "PIF_1em6": "s", "PIF_1em12": "D", "NEOPIC_DSE": "^",
             "NEOPIC_NUFFT": "v", "BH_0p5": "P"}


def fit_linear(Np, T):
    A = np.column_stack([Np / T, 1.0 / T])
    (a, b), *_ = np.linalg.lstsq(A, np.ones_like(T), rcond=None)
    return a, b


def fig_timing(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.75), sharey=True)
    used = []
    for ax, dim in zip(axes, (2, 3)):
        for method, impl, fname in TIMING[dim]:
            f = os.path.join(data, "performance_timings", fname)
            if not os.path.exists(f):
                continue
            dat = np.loadtxt(f, comments="#")
            Np, T = dat[:, 0], dat[:, 1]
            prod = impl == "production"
            col = T_COLORS[method]
            ax.loglog(Np, T, "--" if prod else "-", marker=T_MARKERS[method], color=col,
                      ms=3.2, mfc="white" if prod else col, mew=0.9, lw=1.3, zorder=3)
            if method not in used:
                used.append(method)
            say(f"[timing {dim}D] {method} {impl}: T(N_max={Np[-1]:.3g}) = {T[-1]:.4g} ms, "
                f"{T[-1]/Np[-1]*1e6:.3g} ns/particle")
            if method.startswith("NEOPIC"):
                a, b = fit_linear(Np, T)
                xx = np.logspace(np.log10(Np[0]), np.log10(Np[-1]), 100)
                ax.loglog(xx, a * xx + b, ":", color="k", lw=0.9, zorder=4)
                say(f"[timing {dim}D] {method}: alpha = {a*1e6:.1f} ns/particle, beta = {b:.2f} ms")
        ax.set_xlim(7e3, 3e8)
        ax.set_ylim(1e-1, 1e4)
        ax.set_xlabel(r"number of particles $N_p$")
        ax.grid(True, which="major", alpha=0.4)
        ax.set_title(f"{dim}D", fontsize=8, pad=2)
    axes[0].set_ylabel("time per step [ms]")
    h = [Line2D([], [], color=T_COLORS[m], marker=T_MARKERS[m], ls="-", lw=1.3, ms=3.2,
                label=T_LABELS[m]) for m in used]
    h += [Line2D([], [], color="k", ls="-", lw=1.0, marker="o", ms=3, label="Python/PyTorch (filled)"),
          Line2D([], [], color="k", ls="--", lw=1.0, marker="o", ms=3, mfc="white",
                 label="IPPL / Ryoanji C++ (open)"),
          Line2D([], [], color="k", ls=":", lw=0.9, label=r"fit $\alpha N_p+\beta$")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=6.6, frameon=False,
               columnspacing=1.0, handlelength=2.4)
    panel_label(axes[0], "a", x=0.03, y=0.97)
    panel_label(axes[1], "b", x=0.03, y=0.97)
    save(fig, out, "fig_timing")


# =============================================================================
# Cost of NEOPIC (NUFFT, 3D) for different numbers of layers, widths and modes
# (sub-networks of the trained 5-mini-app model, make_subset_checkpoint.py)
# =============================================================================
CM_DV_COLORS = {8: "tab:blue", 16: "tab:green", 32: "tab:red"}
CM_L_MARKERS = {2: "o", 3: "s", 4: "^"}


def cost_models_table(data):
    import csv
    f = os.path.join(data, "performance_timings", "cost_models.csv")
    rows = list(csv.DictReader(open(f)))
    T = {}
    P = {}
    for r in rows:
        k = (int(r["n_layers"]), int(r["dv"]), int(r["m"]))
        T[k + (int(r["n_particles"]),)] = float(r["time_per_step_ms"])
        P[k] = int(r["n_params"])
    nps = sorted({k[3] for k in T})
    out = []
    for k in sorted(P):
        n1, n2 = nps[0], nps[-1]
        t1, t2 = T[k + (n1,)], T[k + (n2,)]
        alpha = (t2 - t1) / (n2 - n1) * 1e6          # ns per particle
        beta = t1 - alpha * n1 * 1e-6                # ms
        out.append(dict(L=k[0], dv=k[1], m=k[2], params=P[k], alpha=alpha, beta=beta,
                        t_max=t2, n_max=n2))
    return out


def fig_cost_models(data, out):
    tab = cost_models_table(data)
    x = np.array([r["L"] * r["dv"] for r in tab], float)
    a = np.array([r["alpha"] for r in tab])
    c = np.polyfit(x, a, 1)                          # alpha = c[0] L d_v + c[1]
    say(f"[cost models] alpha = {c[0]:.3f} L d_v + {c[1]:.2f} ns/particle, max rel. dev. "
        f"{np.max(np.abs(np.polyval(c, x) - a) / a):.3f}")
    for r in tab:
        say(f"[cost models] L={r['L']} dv={r['dv']:2d} m={r['m']:2d}: params {r['params']:.3g}, "
            f"alpha {r['alpha']:.1f} ns/particle, beta {r['beta']:.1f} ms, "
            f"T({r['n_max']:.0e}) {r['t_max']:.1f} ms")

    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.3))
    for r in tab:
        kw = dict(color=CM_DV_COLORS[r["dv"]], marker=CM_L_MARKERS[r["L"]], ls="none",
                  ms=4.2 if r["m"] == 16 else 3.4, mew=0.9,
                  mfc=CM_DV_COLORS[r["dv"]] if r["m"] == 16 else "white", zorder=3)
        axes[0].plot(r["L"] * r["dv"], r["alpha"], **kw)
        axes[1].plot(r["params"], r["t_max"], **kw)
    xx = np.array([0.0, 140.0])
    axes[0].plot(xx, np.polyval(c, xx), "-", color="0.4", lw=0.9, zorder=2)
    axes[0].set_xlim(0, 140)
    axes[0].set_ylim(0, None)
    axes[0].set_xlabel(r"$L\,d_v$")
    axes[0].set_ylabel(r"cost per particle $\alpha$ [ns]")
    panel_label(axes[0], "a", x=0.04, y=0.95)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("number of parameters")
    axes[1].set_ylabel("time per step [ms]")
    axes[1].text(0.96, 0.05, rf"$N_p={sci_tex(tab[0]['n_max'], 0)}$", transform=axes[1].transAxes,
                 ha="right", va="bottom", fontsize=7.5)
    panel_label(axes[1], "b", x=0.04, y=0.95)
    for ax in axes:
        ax.grid(True, which="major", alpha=0.4)

    h = [Line2D([], [], color=CM_DV_COLORS[d], marker="o", ls="none", ms=4, label=rf"$d_v={d}$")
         for d in (8, 16, 32)]
    h += [Line2D([], [], color="k", marker=CM_L_MARKERS[L], ls="none", ms=4, mfc="none",
                 label=rf"$L={L}$") for L in (2, 3, 4)]
    h += [Line2D([], [], color="k", marker="o", ls="none", ms=4, label=r"$m=16$ (filled)"),
          Line2D([], [], color="k", marker="o", ls="none", ms=3.4, mfc="white",
                 label=r"$m=8$ (open)"),
          Line2D([], [], color="0.4", lw=0.9,
                 label=rf"$\alpha={c[0]:.2f}\,L d_v+{c[1]:.1f}$ ns")]
    fig.legend(handles=h, loc="outside lower center", ncol=5, fontsize=6.6, frameon=False,
               columnspacing=0.9, handlelength=1.6)
    save(fig, out, "fig_cost_models")

# =============================================================================
# 1D-1V weak Landau: implicit-midpoint vs leapfrog time integration with NEOPIC
# =============================================================================
IMP_DTS = ["0p05", "0p25", "0p5", "1p0", "1p5", "2p0", "2p5"]
IMP_COLORS = {"pif": METHOD_COLORS["pif"], "exp": "tab:purple", "imp": METHOD_COLORS["neopic"]}
IMP_NAMES = {"pif": "PIF, leapfrog", "exp": "NEOPIC, leapfrog",
             "imp": "NEOPIC, implicit midpoint"}
IMP_TTRAIN = 30.0          # 600 training steps of dt = 0.05
OMEGA_L = 1.4156           # Langmuir frequency of the k = 0.5 mode


def _dt_value(tag):
    return float(tag.replace("p", "."))


def implicit_records(data, dt):
    """Leapfrog PIF (reference), leapfrog NEOPIC and implicit-midpoint NEOPIC at one dt."""
    base = os.path.join(data, "1D_implicit_results", "weakLandau")

    def path(sub, which):
        return os.path.join(base, sub, f"eval_{dt}", "diagnostics",
                            f"{which}_weakLandau_pif_N100000_run1.npz")
    paths = {"pif": path("explicit_NEOPIC", "ref"),
             "exp": path("explicit_NEOPIC", "pred"),
             "imp": path("implicit_NEOPIC", "pred")}
    return {k: load(p) for k, p in paths.items() if os.path.exists(p)}


def fig_implicit1d(data, out, panels=("0p05", "1p0", "2p0")):
    fig, axes = plt.subplots(2, 2, figsize=(TEXTW, 3.5))
    th = []
    for ax, dt, lab in zip((axes[0, 0], axes[0, 1], axes[1, 0]), panels, "abc"):
        R = implicit_records(data, dt)
        for k, ls, lw, z in (("pif", "-", LW_REF, 2), ("exp", "--", LW_PRED, 3),
                             ("imp", "-", LW_PRED, 4)):
            if k in R:
                # the implicit run records its diagnostics after the step, i.e. at
                # t = (n+1) dt; the leapfrog runs record them at t = n dt
                t = tgrid(R[k]) + (float(R[k]["dt"]) if k == "imp" else 0.0)
                ax.plot(t, R[k]["Ex"], ls, color=IMP_COLORS[k], lw=lw, zorder=z)
        if dt == panels[0] and "pif" in R:
            th = theory_lines(ax, "weakLandau", tgrid(R["pif"]), R["pif"]["Ex"], 0.5, dim=1)
        ax.axvline(IMP_TTRAIN, **TRAIN_LINE)
        ylog(ax)
        ax.set_xlim(0, 60)
        ax.set_xlabel(TIME)
        ax.set_title(rf"$\Delta t\,\omega_p={_dt_value(dt):g}$", fontsize=8, pad=2)
        panel_label(ax, lab)
    axes[0, 0].set_ylabel(r"$W_x=\int E_x^2\,dx$")
    axes[1, 0].set_ylabel(r"$W_x=\int E_x^2\,dx$")

    ax = axes[1, 1]
    x = [_dt_value(d) for d in IMP_DTS]
    for k, mk in (("pif", "o"), ("exp", "s"), ("imp", "^")):
        y = []
        for dt in IMP_DTS:
            R = implicit_records(data, dt)
            y.append(float(np.max(rel_change(R[k]["energy"]))) if k in R else np.nan)
        say(f"[implicit 1D] {k}: max rel. energy change vs dt " +
            ", ".join(f"{d}:{v:.2e}" for d, v in zip(x, y)))
        ax.loglog(x, y, "-", marker=mk, color=IMP_COLORS[k],
                  lw=LW_REF if k == "pif" else LW_PRED, ms=3.8 if k == "pif" else 3.2,
                  mfc="white" if k == "exp" else IMP_COLORS[k], mew=0.9,
                  zorder={"pif": 2, "exp": 3, "imp": 4}[k])
    # leapfrog unstable for the Langmuir mode: omega dt > 2 (shaded, so that it is
    # not confused with the dotted end-of-training line of panels (a)-(c))
    ax.set_xlim(0.04, 3.2)
    ax.axvspan(2.0 / OMEGA_L, 3.2, color="0.9", lw=0, zorder=0)
    ax.text(0.985, 0.04, "leapfrog\nunstable", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.6, color="0.3")
    ax.set_xlabel(r"$\Delta t\,\omega_p$")
    ax.set_ylabel("max. relative energy change")
    ax.grid(True, which="major", alpha=0.4)
    panel_label(ax, "d", x=0.03, y=0.96)

    h = [Line2D([], [], color=IMP_COLORS[k], ls=ls, lw=lw, label=IMP_NAMES[k])
         for k, ls, lw in (("pif", "-", LW_REF), ("exp", "--", LW_PRED), ("imp", "-", LW_PRED))]
    h += [Line2D([], [], **TRAIN_LINE, label="end of training data")]
    h += [hh for hh, _ in th[:1]]
    if th:
        h[-1].set_label(th[0][1])
    fig.legend(handles=h, loc="outside lower center", ncol=3, fontsize=6.8, frameon=False,
               columnspacing=1.0, handlelength=2.4)
    save(fig, out, "fig_implicit1d")


# =============================================================================
# Time-step convergence, magnetized cloud (2D multi-app model, PIF reference)
# =============================================================================
DTC_RUNS = [("0p02", 0.02), ("0p01", 0.01), ("0p005", 0.005), ("0p0025", 0.0025),
            ("0p00125", 0.00125), ("0p000625", 0.000625), ("0p0003125", 0.0003125)]
DTC_OMEGA = 300.0          # |q/m| B_z of the cyclotron case
DTC_DT_TRAIN = 0.01        # time step of the training data
DTC_FIT_MAX = 0.0025       # fit the order on dt <= this value
DTC_STYLE = {   # comparison: label, colour, marker, line width, zorder
    "pif_finest": (r"PIF($\Delta t$) vs PIF($\Delta t_{\min}$)", "tab:orange", "s", LW_REF, 2),
    "neopic_finest": (r"NEOPIC($\Delta t$) vs NEOPIC($\Delta t_{\min}$)", "tab:red", "o", LW_PRED, 3),
    "model": (r"NEOPIC($\Delta t$) vs PIF($\Delta t$)", "tab:blue", "^", LW_PRED, 4),
    "total": (r"NEOPIC($\Delta t$) vs PIF($\Delta t_{\min}$)", "tab:purple", "v", LW_PRED, 5),
}


def dtconv_gc(data, comp, it=-1):
    """Guiding-centre error <|x_gc - x_gc,ref|>_p at snapshot it (default: final)."""
    dts, vals, t = [], [], None
    for name, dt in DTC_RUNS:
        f = os.path.join(data, "dt_convergence", "raw", comp, f"{name}.npz")
        if not os.path.exists(f):
            continue
        r = load(f)
        dts.append(dt)
        vals.append(float(r["gc_sum"][it] / r["N"]))
        t = float(r["t"][it])
    return np.array(dts), np.array(vals), t


def dtconv_conservation(data):
    import csv
    out = {}
    f = os.path.join(data, "dt_convergence", "conservation_vs_dt.csv")
    with open(f) as fh:
        for row in csv.DictReader(fh):
            d = out.setdefault(row["code"], {"dt": [], "E": [], "L": []})
            d["dt"].append(float(row["dt"]))
            d["E"].append(float(row["max_rel_dE"]))
            d["L"].append(float(row["max_rel_dLcan"]))
    return {k: {q: np.array(v) for q, v in d.items()} for k, d in out.items()}


def fig_dt_convergence(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.25))
    ax = axes[0]
    t_end = None
    for comp, (lab, col, mk, lw, z) in DTC_STYLE.items():
        dts, v, t_end = dtconv_gc(data, comp)
        ax.loglog(dts, v, "-", color=col, marker=mk, lw=lw, ms=3.8 if lw == LW_REF else 3.2,
                  zorder=z, label=lab)
        say(f"[dt convergence] gc error at t = {t_end:g}, {comp}: " +
            ", ".join(f"{d:g}:{x:.2e}" for d, x in zip(dts, v)))
        if comp.endswith("_finest"):
            m = dts <= DTC_FIT_MAX * (1 + 1e-9)
            C, p = fit_powerlaw(dts[m], v[m])
            loc = [np.log(v[i] / v[i + 1]) / np.log(dts[i] / dts[i + 1]) for i in range(len(v) - 1)]
            say(f"[dt convergence] {comp}: fitted order {-p:.2f} (dt <= {DTC_FIT_MAX:g}); "
                "local orders " + ", ".join(f"{o:.2f}" for o in loc))
            if comp == "neopic_finest":
                anchor = (dts[m][-1], v[m][-1])
    xx = np.array([anchor[0], anchor[0] * 16])
    ax.loglog(xx, 0.3 * anchor[1] * (xx / anchor[0]) ** 2, **THEORY_STYLE)
    ax.text(xx[1], 0.3 * anchor[1] * 16 ** 2 * 0.55, r"$\Delta t^2$", ha="left",
            va="top", fontsize=7.5)
    ax.axvline(DTC_DT_TRAIN, color="0.75", lw=0.9, zorder=0)
    ax.text(DTC_DT_TRAIN * 0.92, 0.04, "training", rotation=90, ha="right", va="bottom",
            transform=ax.get_xaxis_transform(), fontsize=6.6, color="0.35")
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel(rf"guiding-centre error at $t={t_end:g}$")
    sec = ax.secondary_xaxis("top", functions=(lambda d: DTC_OMEGA * d, lambda w: w / DTC_OMEGA))
    sec.set_xlabel(r"$\omega_c\Delta t$", labelpad=2)
    panel_label(ax, "a", x=0.04, y=0.95)

    ax = axes[1]
    cons = dtconv_conservation(data)
    for code, key, col, lw, z in (("PIF", "pif", "tab:orange", LW_REF, 2),
                                  ("NEOPIC", "neopic", "tab:red", LW_PRED, 3)):
        d = cons.get(code)
        if d is None:
            continue
        ax.loglog(d["dt"], d["E"], "-", color=col, marker="o", lw=lw, ms=3.2, zorder=z)
        ax.loglog(d["dt"], d["L"], "--", color=col, marker="s", mfc="white", lw=lw, ms=3.2,
                  zorder=z)
        say(f"[dt convergence] {code}: max rel. energy change " + fmt(d["E"]) +
            "; max rel. L_can change " + fmt(d["L"]))
    ax.axvline(DTC_DT_TRAIN, color="0.75", lw=0.9, zorder=0)
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("max. relative change")
    sec = ax.secondary_xaxis("top", functions=(lambda d: DTC_OMEGA * d, lambda w: w / DTC_OMEGA))
    sec.set_xlabel(r"$\omega_c\Delta t$", labelpad=2)
    panel_label(ax, "b", x=0.96, y=0.05, ha="right", va="bottom")

    h = [Line2D([], [], color=c, marker=mk, lw=lw, ms=3.2, label=lab)
         for lab, c, mk, lw, _ in DTC_STYLE.values()]
    h += [Line2D([], [], color="k", lw=1.0, ls="-", marker="o", ms=3, label="(b) energy"),
          Line2D([], [], color="k", lw=1.0, ls="--", marker="s", mfc="white", ms=3,
                 label=r"(b) $L_{\mathrm{can}}$")]
    fig.legend(handles=h, loc="outside lower center", ncol=2, fontsize=6.6, frameon=False,
               columnspacing=1.0, handlelength=2.4)
    save(fig, out, "fig_dt_convergence")

# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../../../../../6abd2c7a4d537b9eb309cddf/figures")
    ap.add_argument("--out", default=None, help="output directory (default: --data)")
    ap.add_argument("--only", nargs="+", default=None)
    a = ap.parse_args()
    out = a.out or a.data
    os.makedirs(out, exist_ok=True)
    jobs = {
        "tf": lambda: fig_teacher_forcing(a.data, out),
        "inloop": lambda: fig_inloop_scaling(a.data, out),
        "history": lambda: fig_inloop_history(a.data, out),
        "general": lambda: fig_generalization(a.data, out),
        "multi2d": lambda: fig_multiapp2d_errors(a.data, out),
        "field2d": lambda: fig_field2d(a.data, out),
        "cons2d": lambda: fig_conservation2d(a.data, out),
        "cyclotron": lambda: (fig_cyclotron_snapshots(a.data, out),
                              fig_cyclotron_snapshots(a.data, out, quantity="dE"),
                              fig_cyclotron_diagnostics(a.data, out)),
        "field3d": lambda: fig_field3d(a.data, out),
        "noise3d": lambda: fig_noise3d(a.data, out),
        "cons3d": lambda: conservation3d(a.data),
        "penning": lambda: fig_penning(a.data, out),
        "timing": lambda: fig_timing(a.data, out),
        "costmodels": lambda: fig_cost_models(a.data, out),
        "implicit1d": lambda: fig_implicit1d(a.data, out),
        "dtconv": lambda: fig_dt_convergence(a.data, out),
    }
    for name, job in jobs.items():
        if a.only is None or name in a.only:
            job()
    if a.only is None:
        with open(os.path.join(out, "paper_figures_summary.txt"), "w") as f:
            f.write("\n".join(SUMMARY) + "\n")


if __name__ == "__main__":
    main()
