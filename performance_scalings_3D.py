import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# (method key, implementation, data file); "production" = C++ codes
DATASETS = [
    ("PIC",          "production", "timings_PIC_IPPL_3D.txt"),
    ("PIC",          "python",     "timings_PIC_3D.txt"),
    ("PIF_1em6",     "production", "timings_PIF_1em6_IPPL_3D.txt"),
    ("PIF_1em6",     "python",     "timings_PIF_1em6_3D.txt"),
    ("PIF_1em12",    "production", "timings_PIF_1em12_IPPL_3D.txt"),
    ("PIF_1em12",    "python",     "timings_PIF_1em12_3D.txt"),
    ("BH_0p5",       "production", "timings_BH_0p5_3D.txt"),
    ("NEOPIC_DSE",   "python",     "timings_NEOPIC_3D.txt"),
    ("NEOPIC_NUFFT", "python",     "timings_NEOPIC_NUFFT_3D.txt"),
]
PRODUCTION_LABEL = "Production (IPPL / Ryoanji)"
OUTFILE = "timing_scaling_3D_loglog"

# -------------------------------------------------------------
# Consistent styling across the 2D and 3D figures
#   colour     -> numerical method (same colour in 2D and 3D)
#   line style -> implementation: solid = Python/PyTorch,
#                 dashed (open markers) = production C++ code
# -------------------------------------------------------------
COLORS = {
    "PIC":            "tab:blue",
    "PIF_1em6":       "tab:orange",
    "PIF_1em12":      "tab:green",
    "NEOPIC_DSE":     "tab:red",
    "NEOPIC_NUFFT":   "tab:brown",
    "BH_0p5":         "tab:gray",
}
METHOD_LABELS = {
    "PIC":          "PIC",
    "PIF_1em6":     r"PIF ($10^{-6}$)",
    "PIF_1em12":    r"PIF ($10^{-12}$)",
    "NEOPIC_DSE":   "NEOPIC DSE",
    "NEOPIC_NUFFT": "NEOPIC NUFFT",
    "BH_0p5":       r"BH ($\theta=0.5$)",
}
MARKERS = {
    "PIC": "o", "PIF_1em6": "s", "PIF_1em12": "D",
    "NEOPIC_DSE": "^", "NEOPIC_NUFFT": "v", "BH_0p5": "P",
}

# Methods for which the model T(N_p) = alpha*N_p + beta is fitted
FIT_METHODS = {"NEOPIC_DSE", "NEOPIC_NUFFT"}

# -------------------------------------------------------------
# Publication-style settings
# -------------------------------------------------------------
plt.rcParams.update({
    "font.size": 16,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "legend.fontsize": 13,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "lines.linewidth": 2.5,
    "axes.linewidth": 1.5,
})


def fit_linear_model(Np, T):
    """Fit T = alpha*Np + beta, minimising the *relative* residual
    (T_fit - T)/T so that all N_p (spanning several decades) carry
    equal weight. Returns alpha [ms per particle], beta [ms]."""
    A = np.column_stack([Np / T, 1.0 / T])
    (alpha, beta), *_ = np.linalg.lstsq(A, np.ones_like(T), rcond=None)
    return alpha, beta


fig, ax = plt.subplots(figsize=(9, 8))
used_methods = []
fit_labels = {}

for method, impl, filename in DATASETS:
    data = np.loadtxt(filename, comments="#")
    Np, T = data[:, 0], data[:, 1]          # time per step in ms

    production = impl == "production"
    color = COLORS[method]
    ax.loglog(
        Np, T,
        linestyle="--" if production else "-",
        marker=MARKERS[method],
        color=color,
        markersize=7,
        markerfacecolor="white" if production else color,
        markeredgewidth=1.8,
        linewidth=2.5,
        zorder=3,
    )
    if method not in used_methods:
        used_methods.append(method)

    if method in FIT_METHODS:
        alpha, beta = fit_linear_model(Np, T)
        Np_line = np.logspace(np.log10(Np[0]), np.log10(Np[-1]), 200)
        ax.loglog(Np_line, alpha * Np_line + beta, ":",
                  color="black", linewidth=1.8, zorder=4)
        max_rel = np.max(np.abs((alpha * Np + beta - T) / T))
        alpha_ns = alpha * 1e6               # ms/particle -> ns/particle
        fit_labels[method] = (rf" ($\alpha={alpha_ns:.0f}$ ns, "
                              rf"$\beta={beta:.1f}$ ms)")
        print(f"{METHOD_LABELS[method]}: alpha = {alpha_ns:.2f} ns/particle, "
              f"beta = {beta:.3f} ms, max rel. deviation = {100*max_rel:.1f}%")

# -------------------------------------------------------------
# Legends: one for methods (colour), one for implementation/fit (style)
# -------------------------------------------------------------
method_handles = [
    Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle="-",
           linewidth=2.5, markersize=7,
           label=METHOD_LABELS[m] + fit_labels.get(m, ""))
    for m in used_methods
]
style_handles = [
    Line2D([], [], color="black", linestyle="-", linewidth=2.0,
           label="Python / PyTorch (filled markers)"),
    Line2D([], [], color="black", linestyle="--", linewidth=2.0,
           label=PRODUCTION_LABEL + " (open markers)"),
    Line2D([], [], color="black", linestyle=":", linewidth=1.8,
           label=r"fit $\alpha N_p + \beta$"),
]
leg1 = ax.legend(handles=method_handles, loc="upper center",
                 bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
ax.add_artist(leg1)
ax.legend(handles=style_handles, loc="lower right", frameon=True)

# Common axis ranges for the 2D and 3D figures (side-by-side comparison)
XLIM = (7e3, 3e8)
YLIM = (1e-1, 1e4)
ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
ax.set_xlabel(r"Number of particles $N_p$")
ax.set_ylabel("Time per step (ms)")
ax.grid(True, which="both", linestyle="--", linewidth=0.8, alpha=0.3)

fig.tight_layout()
fig.savefig(OUTFILE + ".png", dpi=400, bbox_inches="tight", bbox_extra_artists=(leg1,))
fig.savefig(OUTFILE + ".pdf", bbox_inches="tight", bbox_extra_artists=(leg1,))
if "--no-show" not in sys.argv:
    plt.show()
