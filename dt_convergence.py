#!/usr/bin/env python3
"""
Time-step convergence of NEOPIC and PIF for the 2D magnetized electron cloud
(test case "cyclotron"), from the runs of
delta_t_convergence_scripts/submit_jobs_delta_t_convergence_check_cyclotron.py.

Input, one directory per time step (eval.py with ref = pif, saveEvery = 0.1/dt):
  <base>/eval_<name>/Inference_<N>_cyclotron.h5       NEOPIC: pos, vel, Eout (+ vel_half)
  <base>/eval_<name>/Reference_pif_<N>_cyclotron.h5   PIF:    pos_pif, vel_pif, Eout_pif
  <base>/eval_<name>/diagnostics/{pred,ref}_cyclotron_pif_N<N>_run<id>.npz  (optional)
Every run stores snapshots at t = 0, 0.1, 0.2, ...; "vel" is the time-centred
velocity (v^{n-1/2}+v^{n+1/2})/2 at t_n. All runs start from the same particles
(same seed), and particle order is preserved, so runs are compared particle by
particle.

Comparisons (--comparisons)
  neopic_finest  NEOPIC(dt) vs NEOPIC(dt_min)   time-step error of NEOPIC
  pif_finest     PIF(dt)    vs PIF(dt_min)      time-step error of PIF
  neopic_succ    NEOPIC(dt) vs NEOPIC(dt/2)     successive differences; observed
  pif_succ       PIF(dt)    vs PIF(dt/2)        order p = log2(e(dt)/e(dt/2))
  model          NEOPIC(dt) vs PIF(dt)          model error at the same dt
  total          NEOPIC(dt) vs PIF(dt_min)      model + time-step error

Quantities, per snapshot
  gc   mean distance of the guiding centres x + (v x e_z)/Omega, Omega = (q/m) B_z
       (removes the gyration phase, which is not resolved at large Omega dt)
  x    mean distance |x - x_ref| of the particles (gyrophase-sensitive)
  v    sum_p |v - v_ref|_1 / sum_p |v_ref|_1
  E    sum_p |E - E_ref|_1 / max_t sum_p |E_ref|_1   (as in in_loop.py, "fixed")
  rho  relative error of the density Fourier modes 0 < |n_i| <= nmax on a box of
       length L, rho_hat(k) = (1/N) sum_p exp(-i k.x_p), k = 2 pi n / L
       (particle-paired, so the sampling noise largely cancels; ensemble level)
  rhoH the same with weight 1/|n|^2 (H^{-1} norm, i.e. the field-energy norm of
       the density difference on the periodic box)

What to expect. With Omega_c = 300 the Boris gyrophase error over T = 3 is
Omega^3 dt^2 T / 12, about 0.7 rad even at the finest dt. The gyration phase of
the individual particles is therefore not converged, and x, v and E (sensitive
to displacements of the order of the gyroradius) level off. The guiding centres
and the density (gc, rhoH, rho) carry the convergence order.

The guiding centre uses the time-centred velocity; for Boris its definition
error is O((Omega dt)^2) r_L, i.e. of the same order as the scheme.

Note: the cyclotron runs take the initial velocity as v^{-1/2}. The initial
state then differs between time steps by O(dt), so first order is expected
asymptotically unless a half-step start is used (Remark rem:integrators).

Usage
  python dt_convergence.py all --base-dir <...>/model_evaluations/cyclotron/dt_convergence
  python dt_convergence.py compute --comparisons neopic_succ pif_succ
  python dt_convergence.py plot --metric mean --fit-max-dt 0.0025

Raw results : <out>/raw/<comparison>/<name>.npz  (per-snapshot sums)
Figures/CSV : <out>/
"""

import argparse
import csv
import os

import numpy as np

import neopic_error_tools as T
import matplotlib.pyplot as plt

# ============================================================
# Configuration (edit here)
# ============================================================
BASE_DIR = "."
OUT_DIR = "dt_convergence_analysis"

# directory suffix -> dt (as in the submit script)
EVAL_RESOLUTIONS = {
    "0p02": 0.02,
    "0p01": 0.01,
    "0p005": 0.005,
    "0p0025": 0.0025,
    "0p00125": 0.00125,
    "0p000625": 0.000625,
    "0p0003125": 0.0003125,
}
N_PARTICLES = 1_000_000
TEST_CASE = "cyclotron"
RUN_ID = 1
QM = -1.0            # q/m of the electrons
BZ = 300.0           # external field B_z (pic_plotter.py, cyclotron)
SAVE_DT = 0.1        # spacing of the stored snapshots
BOX = 1.0            # domain length of the cyclotron case (pic_plotter.py: L = [1, 1])

NEOPIC_FILE = "{base}/eval_{name}/Inference_{n}_{case}.h5"
PIF_FILE = "{base}/eval_{name}/Reference_pif_{n}_{case}.h5"
NEOPIC_KEYS = ("pos", "vel", "Eout")
PIF_KEYS = ("pos_pif", "vel_pif", "Eout_pif")
DIAG_FILE = "{base}/eval_{name}/diagnostics/{kind}_{case}_pif_N{n}_run{run}.npz"

COMPARISONS = ["neopic_finest", "pif_finest", "neopic_succ", "pif_succ", "model", "total"]
QUANTITIES = ["gc", "rhoH", "rho", "E", "x", "v"]

COMP_STYLE = {   # label, colour, marker, linestyle
    "neopic_finest": ("NEOPIC vs NEOPIC($\\Delta t_{\\min}$)", "tab:red", "o", "-"),
    "pif_finest": ("PIF vs PIF($\\Delta t_{\\min}$)", "tab:orange", "s", "-"),
    "neopic_succ": ("NEOPIC($\\Delta t$) vs NEOPIC($\\Delta t/2$)", "tab:red", "o", "--"),
    "pif_succ": ("PIF($\\Delta t$) vs PIF($\\Delta t/2$)", "tab:orange", "s", "--"),
    "model": ("NEOPIC vs PIF, same $\\Delta t$", "tab:blue", "^", "-"),
    "total": ("NEOPIC vs PIF($\\Delta t_{\\min}$)", "tab:purple", "v", "-"),
}
Q_LABEL = {
    "gc": "guiding-centre error $\\langle|x_{gc}-x_{gc,ref}|\\rangle_p$",
    "x": "position error $\\langle|x-x_{ref}|\\rangle_p$",
    "v": "$\\|v-v_{ref}\\|_1/\\|v_{ref}\\|_1$",
    "E": "$\\|E-E_{ref}\\|_1/\\max_t\\|E_{ref}\\|_1$",
    "rhoH": "density error, $H^{-1}$ (field) weight",
    "rho": "density-mode error $\\|\\hat\\rho-\\hat\\rho_{ref}\\|/\\|\\hat\\rho_{ref}\\|$",
}


# ============================================================
# Runs and pairs
# ============================================================
def sorted_runs():
    """[(name, dt)] from coarse to fine."""
    return sorted(EVAL_RESOLUTIONS.items(), key=lambda kv: -kv[1])


def run_file(kind, base, name, n):
    tpl = NEOPIC_FILE if kind == "neopic" else PIF_FILE
    return tpl.format(base=base, name=name, n=n, case=TEST_CASE)


def keys(kind):
    return NEOPIC_KEYS if kind == "neopic" else PIF_KEYS


def pairs(comp):
    """[(name, dt, (kind_a, name_a), (kind_b, name_b))] for one comparison."""
    runs = sorted_runs()
    fine = runs[-1][0]
    out = []
    for i, (name, dt) in enumerate(runs):
        if comp in ("neopic_finest", "pif_finest"):
            kind = comp.split("_")[0]
            if name != fine:
                out.append((name, dt, (kind, name), (kind, fine)))
        elif comp in ("neopic_succ", "pif_succ"):
            kind = comp.split("_")[0]
            if i + 1 < len(runs):
                nxt, dt_next = runs[i + 1]
                if not np.isclose(dt_next, dt / 2):
                    print(f"  note: {comp} pairs dt = {dt} with {dt_next} (not dt/2)")
                out.append((name, dt, (kind, name), (kind, nxt)))
        elif comp == "model":
            out.append((name, dt, ("neopic", name), ("pif", name)))
        elif comp == "total":
            out.append((name, dt, ("neopic", name), ("pif", fine)))
        else:
            raise ValueError(comp)
    return out


# ============================================================
# Per-snapshot sums
# ============================================================
def guiding_centre(x, v, omega):
    """x + (v x e_z)/Omega for (Np, 2) arrays."""
    return x + np.stack([v[:, 1], -v[:, 0]], axis=1) / omega


def _powers(x, nmax, box):
    """exp(-2 pi i n x / box) for n = -nmax..nmax as a (2 nmax + 1, N) array (by recursion)."""
    b = np.exp(-2j * np.pi * x / box).astype(np.complex64)
    P = np.empty((2 * nmax + 1, x.size), np.complex64)
    P[nmax] = 1.0
    for k in range(1, nmax + 1):
        P[nmax + k] = P[nmax + k - 1] * b
    P[:nmax] = np.conj(P[2 * nmax:nmax:-1])
    return P


def density_modes(x, nmax, box):
    """rho_hat(n) = (1/N) sum_p exp(-2 pi i n.x_p / box), n_i in [-nmax, nmax]."""
    out = (_powers(x[:, 0], nmax, box) @ _powers(x[:, 1], nmax, box).T).astype(np.complex128)
    out /= x.shape[0]
    out[nmax, nmax] = 0.0           # drop the mean
    return out


def density_sums(ra, rb, nmax):
    """Unweighted and H^{-1}-weighted (1/|n|^2) norms of rho_a - rho_b and of rho_b,
    from the density modes ra, rb (density_modes)."""
    n = np.arange(-nmax, nmax + 1)
    n2 = (n[:, None] ** 2 + n[None, :] ** 2).astype(float)
    w = np.where(n2 > 0, 1.0 / np.where(n2 > 0, n2, 1.0), 0.0)
    da, db = np.abs(ra - rb) ** 2, np.abs(rb) ** 2
    return (np.sqrt(da.sum()), np.sqrt(db.sum()),
            np.sqrt((w * da).sum()), np.sqrt((w * db).sum()))


def snapshot_times(f, nsnap):
    dt = f.attrs.get("dt")
    every = f.attrs.get("save_every")
    step = float(dt) * float(every) if dt is not None and every is not None else SAVE_DT
    return np.arange(nsnap) * step


_MODE_CACHE = {}


def _cached_modes(fname, t, x, nmax, box):
    """Density modes of one snapshot; the reference runs enter several comparisons."""
    key = (os.path.abspath(fname), t, nmax, box)
    if key not in _MODE_CACHE:
        _MODE_CACHE[key] = density_modes(x, nmax, box)
    return _MODE_CACHE[key]


def compute_pair(fa, fb, ka, kb, omega, nmax, box, desc=""):
    import h5py
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(it, **kw):
            return it

    with h5py.File(fa, "r") as ha, h5py.File(fb, "r") as hb:
        Pa, Va, Ea = (ha[k] for k in ka)
        Pb, Vb, Eb = (hb[k] for k in kb)
        nt = min(Pa.shape[0], Pb.shape[0])
        if Pa.shape[0] != Pb.shape[0]:
            print(f"    WARNING: {Pa.shape[0]} vs {Pb.shape[0]} snapshots, using {nt}")
        ta, tb = snapshot_times(ha, nt), snapshot_times(hb, nt)
        if not np.allclose(ta, tb, atol=1e-9):
            print(f"    WARNING: snapshot times differ (max {np.abs(ta - tb).max():.3g})")
        rec = {k: [] for k in ("x_sum", "gc_sum", "v_num", "v_ref", "E_num", "E_ref", "rho_num", "rho_ref",
                                "rhoH_num", "rhoH_ref")}
        for t in tqdm(range(nt), desc=desc, leave=False):
            xa, xb = T.particles_first(Pa[t]), T.particles_first(Pb[t])
            va, vb = T.particles_first(Va[t]), T.particles_first(Vb[t])
            xa, xb, va, vb = (np.asarray(a, np.float64) for a in (xa, xb, va, vb))
            rec["x_sum"].append(np.linalg.norm(xa - xb, axis=1).sum())
            ga, gb = guiding_centre(xa, va, omega), guiding_centre(xb, vb, omega)
            rec["gc_sum"].append(np.linalg.norm(ga - gb, axis=1).sum())
            a, b = T.l1_sums(va, vb)
            rec["v_num"].append(a), rec["v_ref"].append(b)
            a, b = T.l1_sums(np.asarray(Ea[t], np.float64), np.asarray(Eb[t], np.float64))
            rec["E_num"].append(a), rec["E_ref"].append(b)
            ra = _cached_modes(fa, t, xa, nmax, box)
            rb = _cached_modes(fb, t, xb, nmax, box)
            a, b, c, d = density_sums(ra, rb, nmax)
            rec["rho_num"].append(a), rec["rho_ref"].append(b)
            rec["rhoH_num"].append(c), rec["rhoH_ref"].append(d)
    rec = {k: np.asarray(v) for k, v in rec.items()}
    rec.update(t=ta, N=xa.shape[0])
    return rec


def raw_path(out, comp, name):
    return os.path.join(out, "raw", comp, f"{name}.npz")


def compute(comps, base, out, n, omega, nmax, box, overwrite):
    for comp in comps:
        print(f"[compute] {comp}")
        for name, dt, (ka, na), (kb, nb) in pairs(comp):
            rp = raw_path(out, comp, name)
            if os.path.exists(rp) and not overwrite:
                continue
            fa, fb = run_file(ka, base, na, n), run_file(kb, base, nb, n)
            missing = [f for f in (fa, fb) if not os.path.exists(f)]
            if missing:
                print(f"  missing {missing}, skipping")
                continue
            print(f"  {fa}\n    vs {fb}")
            rec = compute_pair(fa, fb, keys(ka), keys(kb), omega, nmax, box, desc=f"{comp} {name}")
            os.makedirs(os.path.dirname(rp), exist_ok=True)
            np.savez(rp, **rec, dt=dt, file_a=fa, file_b=fb)


# ============================================================
# From sums to error series
# ============================================================
def series(rec, q):
    n = float(rec["N"])
    if q == "x":
        return rec["x_sum"] / n
    if q == "gc":
        return rec["gc_sum"] / n
    if q == "v":
        return rec["v_num"].sum(axis=1) / rec["v_ref"].sum(axis=1)
    if q == "E":
        return rec["E_num"].sum(axis=1) / rec["E_ref"].sum(axis=1).max()
    if q == "rho":
        return rec["rho_num"] / rec["rho_ref"]
    if q == "rhoH":
        return rec["rhoH_num"] / rec["rhoH_ref"]
    raise ValueError(q)


def window(rec, y, tmax):
    t = rec["t"]
    keep = t > 0 if tmax is None else (t > 0) & (t <= tmax + 1e-12)
    return t[keep], y[keep]


def reduce(rec, q, metric, tmax):
    t, y = window(rec, series(rec, q), tmax)
    if len(y) == 0:
        return np.nan
    return float(np.mean(y)) if metric == "mean" else float(y[-1])


def load(path):
    return dict(np.load(path)) if os.path.exists(path) else None


def table(comps, out, metric, tmax):
    """{comp: {q: (dts, values)}} over the available raw files."""
    res = {}
    for comp in comps:
        dts, vals = [], {q: [] for q in QUANTITIES}
        for name, dt, *_ in pairs(comp):
            rec = load(raw_path(out, comp, name))
            if rec is None:
                continue
            dts.append(dt)
            for q in QUANTITIES:
                vals[q].append(reduce(rec, q, metric, tmax))
        if dts:
            res[comp] = {q: (np.array(dts), np.array(v)) for q, v in vals.items()}
    return res


def fit_order(dts, vals, fit_max_dt):
    m = (dts <= fit_max_dt * (1 + 1e-9)) & np.isfinite(vals) & (vals > 0)
    if m.sum() < 2:
        return np.nan, np.nan
    C, p = T.fit_powerlaw(dts[m], vals[m])      # vals = C dt^{-p}
    return C, -p


# ============================================================
# Plots
# ============================================================
def plot_summary(res, omega, metric, fit_max_dt, fname):
    qs = QUANTITIES
    ncol = 3
    nrow = int(np.ceil(len(qs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 4.8 * nrow), squeeze=False)
    for ax in axes.flat[len(qs):]:
        ax.set_visible(False)
    axes = list(axes.flat)
    for ax, q in zip(axes, qs):
        anchor = None
        for comp, by_q in res.items():
            dts, v = by_q[q]
            lab, c, mk, ls = COMP_STYLE[comp]
            ax.loglog(dts, v, ls, color=c, marker=mk, ms=6, label=lab)
            if comp in ("neopic_succ", "neopic_finest") and anchor is None:
                ok = np.isfinite(v) & (v > 0)
                if ok.any():
                    i = np.argmin(np.where(ok, dts, np.inf))
                    anchor = (dts[i], v[i])
        if anchor is not None:
            xx = np.array([anchor[0], anchor[0] * 16])
            for p, ls in ((1, ":"), (2, "-.")):
                ax.loglog(xx, anchor[1] * (xx / anchor[0]) ** p, ls, color="0.4", lw=1.5,
                          label=f"order {p}" if q == qs[0] else None)
        ax.axvline(fit_max_dt, color="0.8", lw=1, zorder=0)
        ax.set_xlabel("$\\Delta t$")
        ax.set_ylabel(("time-averaged " if metric == "mean" else "final ") + Q_LABEL[q], fontsize=11)
        ax.grid(True, which="both", alpha=0.3)
        sec = ax.secondary_xaxis("top", functions=(lambda d: abs(omega) * d, lambda w: w / abs(omega)))
        sec.set_xlabel("$|\\Omega_c|\\Delta t$", fontsize=12)
    axes[0].legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def plot_histories(comp, out, fname, tmax):
    recs = [(dt, load(raw_path(out, comp, name))) for name, dt, *_ in pairs(comp)]
    recs = [(dt, r) for dt, r in recs if r is not None]
    if not recs:
        return
    cmap = plt.get_cmap("viridis")
    ncol = 3
    nrow = int(np.ceil(len(QUANTITIES) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 4.4 * nrow), squeeze=False)
    for ax in axes.flat[len(QUANTITIES):]:
        ax.set_visible(False)
    axes = list(axes.flat)          # a list, not the flat iterator (reused in every loop)
    for i, (dt, rec) in enumerate(recs):
        c = cmap(i / max(len(recs) - 1, 1))
        for ax, q in zip(axes, QUANTITIES):
            t, y = window(rec, series(rec, q), tmax)
            ax.semilogy(t, y, color=c, label=f"$\\Delta t$ = {dt:g}")
    for ax, q in zip(axes, QUANTITIES):
        ax.set_xlabel("Time")
        ax.set_ylabel(Q_LABEL[q], fontsize=11)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8, title=COMP_STYLE[comp][0], title_fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=200)
    plt.close(fig)


def conservation(base, n, out, omega):
    """Relative drift of the total energy and of the canonical angular momentum."""
    rows, data = [], {}
    for kind, lab in (("pred", "NEOPIC"), ("ref", "PIF")):
        dts, dE, dL = [], [], []
        for name, dt in sorted_runs():
            f = DIAG_FILE.format(base=base, name=name, kind=kind, case=TEST_CASE, n=n, run=RUN_ID)
            if not os.path.exists(f):
                continue
            d = np.load(f)
            e = d["energy"] if "energy" in d else None
            lc = d["Lcan"] if "Lcan" in d else None
            de = float(np.max(np.abs(e - e[0])) / abs(e[0])) if e is not None else np.nan
            dl = float(np.max(np.abs(lc - lc[0])) / abs(lc[0])) if lc is not None and lc[0] != 0 else np.nan
            dts.append(dt), dE.append(de), dL.append(dl)
            rows.append([lab, name, dt, abs(omega) * dt, de, dl])
        if dts:
            data[lab] = (np.array(dts), np.array(dE), np.array(dL))
    if not data:
        print("  no diagnostics npz found, conservation plot skipped")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for lab, (dts, dE, dL) in data.items():
        c = "tab:red" if lab == "NEOPIC" else "tab:orange"
        for ax, y in zip(axes, (dE, dL)):
            y = np.where(y > 0, y, np.nan)
            if np.isfinite(y).any():
                ax.loglog(dts, y, "-o", color=c, label=lab)
    axes[0].set_ylabel("max relative change of total energy")
    axes[1].set_ylabel("max relative change of $L_{can}$")
    for ax in axes:
        ax.set_xlabel("$\\Delta t$")
        ax.grid(True, which="both", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "conservation_vs_dt.png"), dpi=200)
    plt.close(fig)
    write_csv(os.path.join(out, "conservation_vs_dt.csv"),
              ["code", "name", "dt", "omega_c_dt", "max_rel_dE", "max_rel_dLcan"], rows)


def write_csv(fname, header, rows):
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def plot_all(comps, base, out, n, omega, metric, fit_max_dt, tmax):
    os.makedirs(out, exist_ok=True)
    res = table(comps, out, metric, tmax)
    if not res:
        print("no raw results found; run 'compute' first")
        return
    tag = f"{metric}" + ("" if tmax is None else f"_t{tmax:g}")
    rows, fits = [], []
    for comp, by_q in res.items():
        for q in QUANTITIES:
            dts, v = by_q[q]
            # observed order between neighbouring time steps (dts sorted coarse -> fine)
            p_next = [np.log(v[i] / v[i + 1]) / np.log(dts[i] / dts[i + 1])
                      if i + 1 < len(v) and v[i] > 0 and v[i + 1] > 0 else np.nan
                      for i in range(len(v))]
            for dt, val, p in zip(dts, v, p_next):
                rows.append([comp, q, dt, abs(omega) * dt, val, p])
            C, p = fit_order(dts, v, fit_max_dt)
            fits.append([comp, q, fit_max_dt, p, C])
    write_csv(os.path.join(out, f"summary_{tag}.csv"),
              ["comparison", "quantity", "dt", "omega_c_dt", metric, "order_to_next_dt"], rows)
    write_csv(os.path.join(out, f"fitted_orders_{tag}.csv"),
              ["comparison", "quantity", "fit_max_dt", "order", "C"], fits)
    print(f"\nfitted orders (dt <= {fit_max_dt:g}, {metric} over t in (0, {tmax or 'T'}]):")
    print("  " + "comparison".ljust(15) + "".join(q.rjust(8) for q in QUANTITIES))
    for comp in res:
        ps = {r[1]: r[3] for r in fits if r[0] == comp}
        print("  " + comp.ljust(15) + "".join(f"{ps[q]:8.2f}" for q in QUANTITIES))
    plot_summary(res, omega, metric, fit_max_dt, os.path.join(out, f"error_vs_dt_{tag}.png"))
    for comp in ("neopic_finest", "neopic_succ", "model"):
        if comp in res:
            plot_histories(comp, out, os.path.join(out, f"history_{comp}.png"), tmax)
    conservation(base, n, out, omega)
    print(f"\nfigures and tables in {out}")


# ============================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["compute", "plot", "all"])
    ap.add_argument("--base-dir", default=BASE_DIR,
                    help="directory that contains the eval_<dt> folders")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--comparisons", nargs="+", default=COMPARISONS, choices=COMPARISONS)
    ap.add_argument("--n", type=int, default=N_PARTICLES)
    ap.add_argument("--qm", type=float, default=QM)
    ap.add_argument("--bz", type=float, default=BZ)
    ap.add_argument("--nmax", type=int, default=16, help="density modes |n_i| <= nmax (rho)")
    ap.add_argument("--box", type=float, default=BOX, help="box length for the density modes")
    ap.add_argument("--metric", default="final", choices=["final", "mean"],
                    help="error at the last snapshot or averaged over the snapshots t > 0")
    ap.add_argument("--tmax", type=float, default=None, help="use snapshots with t <= tmax only")
    ap.add_argument("--fit-max-dt", type=float, default=0.0025,
                    help="fit the order on dt <= this value")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    omega = a.qm * a.bz
    print(f"Omega_c = {omega:g}; Omega_c dt from {abs(omega) * min(EVAL_RESOLUTIONS.values()):.3g} "
          f"to {abs(omega) * max(EVAL_RESOLUTIONS.values()):.3g}")
    if a.stage in ("compute", "all"):
        compute(a.comparisons, a.base_dir, a.out, a.n, omega, a.nmax, a.box, a.overwrite)
    if a.stage in ("plot", "all"):
        plot_all(a.comparisons, a.base_dir, a.out, a.n, omega, a.metric, a.fit_max_dt, a.tmax)


if __name__ == "__main__":
    main()
