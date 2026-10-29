#!/usr/bin/env python3
"""Generate the TikZ sources of the two NEOPIC schematics.

  fig_nufno_schematic.tex  -- the nonuniform Fourier neural operator (NUFNO)
  fig_neopic_loop.tex      -- particle-field cycle vs. NEOPIC cycle

Point clouds are drawn from fixed random seeds; they are illustrations only.
Compile each with pdflatex (standalone class). numpy + matplotlib (colormap) only.
"""
import numpy as np
from matplotlib import cm

# tab colours, as in make_paper_figures.py
COLDEF = r"""
\definecolor{cpic}{HTML}{1F77B4}
\definecolor{cpif}{HTML}{FF7F0E}
\definecolor{cbh}{HTML}{7F7F7F}
\definecolor{cneo}{HTML}{D62728}
\definecolor{code}{HTML}{2CA02C}
\definecolor{cfield}{HTML}{B8860B}
"""

PREAMBLE = r"""\documentclass[border=1pt]{standalone}
\usepackage{amsmath,amssymb,mathrsfs}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,decorations.pathreplacing,fit,backgrounds}
""" + COLDEF + r"""
\begin{document}
\fontsize{8}{9.6}\selectfont
"""

RNG = np.random.default_rng


def rgb(v, cmap=cm.viridis):
    r, g, b, _ = cmap(float(v))
    return "{rgb,1:red,%.3f;green,%.3f;blue,%.3f}" % (r, g, b)


def dots(pts, x0, y0, s, color="black", r=0.022, colors=None):
    """pts in [0,1]^2 -> TikZ fills in a square of side s at (x0,y0) (lower left)."""
    out = []
    for i, (u, v) in enumerate(pts):
        c = colors[i] if colors is not None else color
        out.append(r"\fill[color=%s] (%.3f,%.3f) circle (%.3f);" % (c, x0 + s * u, y0 + s * v, r))
    return "\n".join(out)


def landau_cloud(n, seed, k=2, a=0.45):
    rng = RNG(seed)
    pts = []
    while len(pts) < n:
        u, v, w = rng.random(3)
        if w < (1 + a * np.cos(2 * np.pi * k * u)) / (1 + a):
            pts.append((0.03 + 0.94 * u, 0.03 + 0.94 * v))
    return np.array(pts)


def gauss_cloud(n, seed, sig=0.16):
    rng = RNG(seed)
    p = rng.normal(0.5, sig, size=(4 * n, 2))
    p = p[(p[:, 0] > 0.04) & (p[:, 0] < 0.96) & (p[:, 1] > 0.04) & (p[:, 1] < 0.96)]
    return p[:n]


def quadtree(pts, x0, y0, s, cap=10, depth=0, maxd=5, lo=(0, 0), size=1.0):
    """Return list of TikZ rectangles of a quadtree over pts in [0,1]^2."""
    rects = []
    inside = pts[(pts[:, 0] >= lo[0]) & (pts[:, 0] < lo[0] + size) &
                 (pts[:, 1] >= lo[1]) & (pts[:, 1] < lo[1] + size)]
    if len(inside) > cap and depth < maxd:
        h = size / 2
        rects.append(r"\draw[cbh!80,line width=0.25pt] (%.3f,%.3f) -- (%.3f,%.3f) (%.3f,%.3f) -- (%.3f,%.3f);" % (
            x0 + s * (lo[0] + h), y0 + s * lo[1], x0 + s * (lo[0] + h), y0 + s * (lo[1] + size),
            x0 + s * lo[0], y0 + s * (lo[1] + h), x0 + s * (lo[0] + size), y0 + s * (lo[1] + h)))
        for dx in (0, h):
            for dy in (0, h):
                rects += quadtree(inside, x0, y0, s, cap, depth + 1, maxd, (lo[0] + dx, lo[1] + dy), h)
    return rects


def frame(x0, y0, s, color, lw="0.6pt"):
    return r"\draw[%s,line width=%s] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (color, lw, x0, y0, x0 + s, y0 + s)


def field_arrows(pts, x0, y0, s, sig=0.16, scale=0.55, every=9):
    """2D Gaussian cloud: E(r) ~ (1-exp(-r^2/2 sig^2))/r, outward."""
    out = []
    for i, (u, v) in enumerate(pts):
        if i % every:
            continue
        dx, dy = u - 0.5, v - 0.5
        r = np.hypot(dx, dy) + 1e-9
        e = (1 - np.exp(-r * r / (2 * sig * sig))) / r * sig
        ex, ey = scale * s * e * dx / r * 0.5, scale * s * e * dy / r * 0.5
        out.append(r"\draw[cneo,line width=0.45pt,-{Stealth[length=1.6pt,width=1.4pt]}] (%.3f,%.3f) -- ++(%.3f,%.3f);" % (
            x0 + s * u, y0 + s * v, ex, ey))
    return "\n".join(out)


def cyclotron_points(n, seed, zoom=0.30, it=1198):
    """Particles sampled from the binned density of the Barnes--Hut cyclotron run."""
    import os
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "2D_mini_apps_results", "cyclotron",
                     "with_snapshots_additional_diagnostics", "snapshots", "snap_bh_%d_run1.npz" % it)
    if not os.path.exists(f):
        return gauss_cloud(n, seed)
    d = np.load(f)
    c = d["counts"].astype(float)
    ext = float(d["extent"])
    nb = c.shape[0]
    xc = (np.arange(nb) + 0.5) / nb * 2 * ext - ext
    w = c / c.sum()
    cxm, cym = (w.sum(1) * xc).sum(), (w.sum(0) * xc).sum()
    sel = (np.abs(xc - cxm) < zoom)[:, None] & (np.abs(xc - cym) < zoom)[None, :]
    cc = np.where(sel, c, 0.0).ravel() ** 0.45   # flatten the core so that the arms show
    rng = RNG(seed)
    idx = rng.choice(cc.size, size=n, p=cc / cc.sum())
    ix, iy = np.unravel_index(idx, c.shape)
    h = 2 * ext / nb
    x = xc[ix] + h * (rng.random(n) - 0.5) - cxm
    y = xc[iy] + h * (rng.random(n) - 0.5) - cym
    return np.c_[0.5 + 0.46 * x / zoom, 0.5 + 0.46 * y / zoom]


def miller(rho, th, R0=0.52, a=0.31, kap=1.5, dl=0.55):
    return R0 + a * rho * np.cos(th + dl * np.sin(th)), 0.5 + kap * a * rho * np.sin(th)


def tokamak(x0, y0, s, n=170, seed=5):
    """Illustrative D-shaped cross-section with a flux-aligned mesh and particles."""
    out = []
    th = np.linspace(0, 2 * np.pi, 90)
    for rho in (0.25, 0.5, 0.75):
        u, v = miller(rho, th)
        out.append(r"\draw[cpic!60,line width=0.35pt] plot coordinates {%s} -- cycle;" %
                   " ".join("(%.3f,%.3f)" % (x0 + s * a, y0 + s * b) for a, b in zip(u, v)))
    for t in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        u, v = miller(np.array([0.25, 1.0]), np.array([t, t]))
        out.append(r"\draw[cpic!60,line width=0.35pt] (%.3f,%.3f) -- (%.3f,%.3f);" % (
            x0 + s * u[0], y0 + s * v[0], x0 + s * u[1], y0 + s * v[1]))
    u, v = miller(1.0, th)
    out.append(r"\draw[cpic,line width=0.8pt] plot coordinates {%s} -- cycle;" %
               " ".join("(%.3f,%.3f)" % (x0 + s * a, y0 + s * b) for a, b in zip(u, v)))
    rng = RNG(seed)
    rho = np.sqrt(rng.beta(1.2, 2.2, n)) * 0.95
    t = 2 * np.pi * rng.random(n)
    u, v = miller(rho, t)
    out.append(dots(np.c_[u, v], x0, y0, s, r=0.017))
    return out


# ------------------------------------------------------------------ figure 1
SM = r"\fontsize{6.5}{7.6}\selectfont"
ARR = r"-{Stealth[length=3pt]}"


def fig_nufno():
    L = []
    # ---------------------------------------------- row 1: teachers
    S = 1.55
    ytop = 0.0
    cx = [1.95, 6.0, 10.05]
    names = [r"\textbf{PIC}", r"\textbf{PIF}", r"\textbf{Barnes--Hut}"]
    cols = ["cpic", "cpif", "cbh"]
    descr = [r"$K_h=\mathscr{R}^*\mathscr{L}_h^{-1}\mathscr{R}$ on a mesh:\\ complex geometries, e.g.\ a\\ tokamak cross-section (illustrative)",
             r"$K_h$: truncated Fourier series:\\ smooth densities on\\ periodic domains",
             r"$K_h$ on an adaptive tree:\\ clustered particles, open\\ boundaries (cyclotron, $t=12$)"]
    p_pif = landau_cloud(200, 2, k=1)
    p_bh = cyclotron_points(520, 3)
    for j in range(3):
        x0 = cx[j] - S / 2
        y0 = ytop
        if j == 0:
            L += tokamak(x0, y0, S)
        elif j == 1:
            # smooth periodic density
            n = 24
            h = S / n
            for a_ in range(n):
                for b_ in range(n):
                    u, v = (a_ + 0.5) / n, (b_ + 0.5) / n
                    val = 1 + 0.45 * np.cos(2 * np.pi * u) + 0.25 * np.cos(2 * np.pi * (u + v))
                    L.append(r"\fill[color=%s] (%.3f,%.3f) rectangle ++(%.3f,%.3f);" % (
                        rgb(np.clip(0.05 + 0.22 * val, 0, 1), cm.Oranges), x0 + a_ * h, y0 + b_ * h, h + 0.002, h + 0.002))
            L.append(dots(p_pif, x0, y0, S, r=0.019))
        else:
            L += quadtree(p_bh, x0, y0, S, cap=8, maxd=6)
            L.append(dots(p_bh, x0, y0, S, r=0.013))
        if j > 0:   # the tokamak wall is the boundary of the PIC domain
            L.append(frame(x0, y0, S, cols[j]))
        L.append(r"\node[anchor=south,inner sep=2pt] at (%.3f,%.3f) {%s};" % (cx[j], y0 + S, names[j]))
        L.append(r"\node[anchor=north,align=center,font=%s,inner sep=1pt] at (%.3f,%.3f) {%s};" % (SM, cx[j], y0 - 0.05, descr[j]))
    L.append(r"\node[anchor=south west,font=\fontsize{7}{8.4}\selectfont] at (-0.05,%.3f) {(a) Particle methods (teachers): $\mathbf{E}_h(\mathbf{x}_p)=\int K_h(\mathbf{x}_p,\mathbf{y};X)\,d\mu_X(\mathbf{y})$};" % (ytop + S + 0.35))

    # ---------------------------------------------- data bus
    S2 = 1.6
    y2 = -4.15
    xin = 0.85                    # centre of the input thumbnail
    ybus = -1.3
    L.append(r"\draw[black!55,line width=0.6pt] (%.3f,%.3f) -- (%.3f,%.3f);" % (xin, ybus, cx[2], ybus))
    for c in cx:
        L.append(r"\draw[black!55,line width=0.6pt] (%.3f,%.3f) -- (%.3f,%.3f);" % (c, -1.0, c, ybus))
    L.append(r"\node[anchor=north,font=%s,text=black!75,inner sep=1.5pt] at (%.3f,%.3f) {particles $\{\mathbf{x}_p,w_p\}$};" % (SM, 3.9, ybus))
    L.append(r"\node[anchor=north,font=%s,text=black!75,inner sep=1.5pt] at (%.3f,%.3f) {teacher fields $\{\mathbf{E}^{\mathrm{ref}}_p\}$};" % (SM, 8.6, ybus))
    L.append(r"\draw[%s,black!55,line width=0.6pt] (%.3f,%.3f) -- (%.3f,%.3f);" % (ARR, xin, ybus, xin, y2 + S2 + 0.05))

    # ---------------------------------------------- row 2: the operator
    xi = xin - S2 / 2
    p_in = gauss_cloud(240, 5, sig=0.15)
    L.append(dots(p_in, xi, y2, S2, r=0.019))
    lo = p_in.min(0); hi = p_in.max(0)
    # bounding box of the cloud not drawn (it suggested padding)
    L.append(frame(xi, y2, S2, "black!70", "0.5pt"))
    L.append(r"\node[anchor=north,align=center,inner sep=1.5pt] at (%.3f,%.3f) {$\mu_X=\sum_p w_p\delta_{\mathbf{x}_p}$\\[-1pt]{%s box $\xrightarrow{\,\mathcal{N}_X\,}\mathbb{T}^d$}};" % (xin, y2, SM))

    def block(xc, w, label, fill, draw, name):
        return (r"\node[draw=%s,fill=%s,line width=0.6pt,rounded corners=1.5pt,minimum width=%.2fcm,minimum height=%.2fcm,inner sep=0pt] (%s) at (%.3f,%.3f) {};"
                % (draw, fill, w, S2, name, xc, y2 + S2 / 2) +
                r"\node[rotate=90,font=\fontsize{7}{8}\selectfont] at (%.3f,%.3f) {%s};" % (xc, y2 + S2 / 2, label))

    w = 0.48
    xb = [2.25, 3.0, 3.75, 4.4, 5.05, 5.8, 6.55]
    L.append(block(xb[0], w, r"lifting $\mathcal{P}$", "black!6", "black!60", "P"))
    L.append(block(xb[1], w, r"layer $0$", "cneo!10", "cneo", "F0"))
    L.append(block(xb[2], w, r"layer $1$", "cneo!10", "cneo", "F1"))
    L.append(r"\node at (%.3f,%.3f) {$\cdots$};" % (xb[3], y2 + S2 / 2))
    L.append(block(xb[4], w, r"layer $L\!-\!1$", "cneo!10", "cneo", "F3"))
    L.append(block(xb[5], w, r"projection $\mathcal{Q}$", "black!6", "black!60", "Q"))
    L.append(block(xb[6], w, r"scale, mean", "black!6", "black!60", "M"))
    L.append(r"\draw[%s,line width=0.6pt] (%.3f,%.3f) -- (P.west);" % (ARR, xi + S2 + 0.03, y2 + S2 / 2))
    for a, b in [("P", "F0"), ("F0", "F1"), ("F3", "Q"), ("Q", "M")]:
        L.append(r"\draw[%s,line width=0.6pt] (%s.east) -- (%s.west);" % (ARR, a, b))
    L.append(r"\draw[%s,line width=0.6pt] (F1.east) -- ++(0.17,0);" % ARR)
    L.append(r"\draw[%s,line width=0.6pt] ($(F3.west)+(-0.17,0)$) -- (F3.west);" % ARR)
    L.append(r"\draw[decorate,decoration={brace,amplitude=3pt},cneo,line width=0.5pt] (%.3f,%.3f) -- node[above=2pt,font=%s,text=cneo!75!black]{Fourier layers} (%.3f,%.3f);" % (xb[1] - w / 2, y2 + S2 + 0.06, SM, xb[4] + w / 2, y2 + S2 + 0.06))
    # output
    xo = 7.25
    p_out = gauss_cloud(240, 5, sig=0.15)
    L.append(dots(p_out, xo, y2, S2, color="black!50", r=0.019))
    L.append(field_arrows(p_out, xo, y2, S2, sig=0.15, scale=0.42, every=4))
    L.append(frame(xo, y2, S2, "cneo", "0.6pt"))
    L.append(r"\draw[%s,line width=0.6pt] (M.east) -- (%.3f,%.3f);" % (ARR, xo - 0.03, y2 + S2 / 2))
    L.append(r"\node[anchor=north,align=center,inner sep=1.5pt] at (%.3f,%.3f) {$\mathbf{E}_\theta[\mu_X](\mathbf{x}_p)$};" % (xo + S2 / 2, y2))
    # loss
    L.append(r"\node[draw=black!50,dashed,rounded corners=1.5pt,align=center,font=%s,inner sep=2pt] (loss) at (%.3f,%.3f) {training loss\\ $\mathbf{E}_\theta$ vs.\ $\mathbf{E}^{\mathrm{ref}}_p$};" % (SM, cx[2], y2 + S2 / 2))
    L.append(r"\draw[%s,black!55,dashed,line width=0.5pt] (%.3f,%.3f) -- (loss.west);" % (ARR, xo + S2 + 0.03, y2 + S2 / 2))
    L.append(r"\draw[%s,black!55,dashed,line width=0.5pt] (%.3f,%.3f) -- (loss.north);" % (ARR, cx[2], ybus))
    L.append(r"\node[anchor=south west,font=\fontsize{7}{8.4}\selectfont] at (-0.05,%.3f) {(b) NUFNO $\mathbf{E}_\theta$: one operator on measures, no mesh};" % (y2 + S2 + 0.45))

    # ---------------------------------------------- row 3: one Fourier layer
    S3 = 1.1
    y3 = -7.25
    zb = (0.0, y3 - 0.78, 11.95, y3 + S3 + 0.78)
    L.append(r"\draw[cneo,dashed,rounded corners=3pt,line width=0.5pt,fill=cneo!3] (%.3f,%.3f) rectangle (%.3f,%.3f);" % zb)
    L.append(r"\draw[cneo,dashed,line width=0.4pt] (F1.south west) -- (%.3f,%.3f);" % (zb[0] + 0.25, zb[3]))
    L.append(r"\draw[cneo,dashed,line width=0.4pt] (F1.south east) -- (%.3f,%.3f);" % (zb[2] - 0.25, zb[3]))
    L.append(r"\node[anchor=north west,font=\fontsize{7}{8.4}\selectfont,text=cneo!75!black] at (%.3f,%.3f) {(c) Fourier layer $\ell$ at the particles};" % (zb[0] + 0.05, zb[3] - 0.02))
    pc = landau_cloud(140, 7, k=1, a=0.3)
    f = 0.5 + 0.35 * np.sin(2 * np.pi * pc[:, 0]) * np.cos(np.pi * pc[:, 1]) + 0.1 * RNG(8).standard_normal(len(pc))
    g = 0.5 + 0.3 * np.sin(2 * np.pi * pc[:, 0] + 0.6) * np.cos(np.pi * pc[:, 1])
    yl = y3
    yy = yl + S3 / 2
    xa, xg1, xg2, xs2 = 0.3, 3.3, 5.45, 8.5
    L.append(dots(pc, xa, yl, S3, colors=[rgb(np.clip(v, 0, 1)) for v in f], r=0.028))
    L.append(frame(xa, yl, S3, "black!60", "0.4pt"))
    L.append(r"\node[anchor=south,inner sep=1.5pt] at (%.3f,%.3f) {$\mathbf{U}^\ell_p$};" % (xa + S3 / 2, yl + S3))

    def modegrid(x0, y0, s, seed, mult=None):
        rng = RNG(seed)
        n = 8
        out = []
        h = s / n
        for i in range(n):
            for j in range(n):
                kx, ky = i - n / 2 + 0.5, j - n / 2 + 0.5
                v = np.exp(-(kx * kx + ky * ky) / 10) * (0.6 + 0.4 * rng.random())
                if mult is not None:
                    v *= mult[i, j]
                out.append(r"\fill[color=%s] (%.3f,%.3f) rectangle ++(%.3f,%.3f);" % (rgb(np.clip(v, 0, 1), cm.magma), x0 + i * h, y0 + j * h, h, h))
        out.append(r"\draw[black!60,line width=0.4pt] (%.3f,%.3f) rectangle ++(%.3f,%.3f);" % (x0, y0, s, s))
        return "\n".join(out)

    mult = 1.3 * np.exp(-((np.arange(8)[:, None] - 3.5) ** 2 + (np.arange(8)[None, :] - 3.5) ** 2) / 14.0)
    L.append(modegrid(xg1, yl, S3, 11))
    L.append(r"\node[anchor=south,inner sep=1.5pt] at (%.3f,%.3f) {$\hat{\mathbf{c}}^{\,\ell}_{\mathbf{k}}$};" % (xg1 + S3 / 2, yl + S3))
    L.append(r"\node[anchor=north,font=%s,inner sep=1.5pt] at (%.3f,%.3f) {$\mathbf{k}\in\mathcal{K}_m$};" % (SM, xg1 + S3 / 2, yl))
    L.append(modegrid(xg2, yl, S3, 11, mult))
    L.append(r"\node[anchor=south,inner sep=1.5pt] at (%.3f,%.3f) {$R_\ell(\mathbf{k})\,\hat{\mathbf{c}}^{\,\ell}_{\mathbf{k}}$};" % (xg2 + S3 / 2, yl + S3))
    L.append(r"\node[anchor=north,font=%s,inner sep=1.5pt] at (%.3f,%.3f) {$\mathbf{k}\in\mathcal{K}_m$};" % (SM, xg2 + S3 / 2, yl))
    L.append(dots(pc, xs2, yl, S3, colors=[rgb(np.clip(v, 0, 1)) for v in g], r=0.028))
    L.append(frame(xs2, yl, S3, "black!60", "0.4pt"))
    L.append(r"\node[anchor=south,inner sep=1.5pt] at (%.3f,%.3f) {$\mathbf{s}^\ell_p$};" % (xs2 + S3 / 2, yl + S3))
    L.append(r"\draw[%s,line width=0.6pt] (%.3f,%.3f) -- node[above,font=\fontsize{6}{7}\selectfont,align=center,inner sep=1.5pt]{type-1 NUDFT\\ or NUFFT} node[below,font=%s]{$\mathbf{x}_p\to\mathbf{k}$} (%.3f,%.3f);" % (ARR, xa + S3 + 0.05, yy, SM, xg1 - 0.05, yy))
    L.append(r"\draw[%s,line width=0.6pt] (%.3f,%.3f) -- node[above,font=%s]{$\odot R_\ell(\mathbf{k})$} (%.3f,%.3f);" % (ARR, xg1 + S3 + 0.05, yy, SM, xg2 - 0.05, yy))
    L.append(r"\draw[%s,line width=0.6pt] (%.3f,%.3f) -- node[above,font=\fontsize{6}{7}\selectfont,align=center,inner sep=1.5pt]{type-2 NUDFT\\ or NUFFT} node[below,font=%s]{$\mathbf{k}\to\mathbf{x}_p$} (%.3f,%.3f);" % (ARR, xg2 + S3 + 0.05, yy, SM, xs2 - 0.05, yy))
    xplus = xs2 + S3 + 0.4
    L.append(r"\node[draw,circle,inner sep=0.3pt,line width=0.5pt] (plus) at (%.3f,%.3f) {$+$};" % (xplus, yy))
    L.append(r"\draw[%s,line width=0.6pt] (%.3f,%.3f) -- (plus.west);" % (ARR, xs2 + S3 + 0.04, yy))
    L.append(r"\node[draw,rounded corners=1pt,inner sep=1.5pt,line width=0.5pt] (sig) at (%.3f,%.3f) {$\sigma$};" % (xplus + 0.55, yy))
    L.append(r"\draw[%s,line width=0.6pt] (plus.east) -- (sig.west);" % ARR)
    L.append(r"\draw[%s,line width=0.6pt] (sig.east) -- ++(0.3,0) node[right,inner sep=1pt] {$\mathbf{U}^{\ell+1}_p$};" % ARR)
    ysk = yl - 0.52
    L.append(r"\draw[%s,line width=0.6pt] (%.3f,%.3f) |- node[pos=0.72,fill=cneo!3,inner sep=1pt,font=%s]{pointwise: $\mathcal{W}_\ell\mathbf{U}^\ell_p+\mathbf{b}_\ell$} (%.3f,%.3f) -- (plus.south);" % (
        ARR, xa + S3 / 2, yl, SM, xplus, ysk))
    return PREAMBLE + r"\begin{tikzpicture}" + "\n" + "\n".join(L) + "\n" + r"\end{tikzpicture}" + "\n" + r"\end{document}" + "\n"


# ------------------------------------------------------------------ figure 2
def fig_loop():
    L = []
    rc = "rounded corners=6pt"
    push = (r"$\dot{\mathbf{x}}_p=\mathbf{v}_p$\\ $\dot{\mathbf{v}}_p=\tfrac{q}{m}\big(\mathbf{E}(\mathbf{x}_p)+\mathbf{v}_p\times\mathbf{B}\big)$"
            r"\\[1pt]{%s particle push (leapfrog, Boris)}" % SM)

    def top(name, cx):
        L.append(r"\node[draw=code,line width=0.8pt,fill=code!6,align=center,inner sep=3pt] (%s) at (%.2f,1.75) {%s};" % (name, cx, push))

    # (a) particle-field method: field solver as a discrete kernel
    top("Ta", 0.0)
    L.append(r"\node[align=center,inner sep=1pt] (St) at (0,-0.05) {field solver\\ $\mathbf{E}_h(\mathbf{x}_p)=\sum_q w_q K_h(\mathbf{x}_p,\mathbf{x}_q;X)$};")
    sub = r"draw=cfield,line width=0.6pt,fill=white,align=center,inner sep=1.5pt,text width=1.27cm,minimum height=0.95cm,anchor=north,font=%s" % SM
    L.append(r"\node[%s] (s1) at (-1.45,-0.55) {mesh/basis\\ $\mathscr{R}^*\mathscr{L}_h^{-1}\mathscr{R}$\\ PIC, PIF};" % sub)
    L.append(r"\node[%s] (s2) at (0,-0.55) {tree\\ multipoles\\ BH, FMM};" % sub)
    L.append(r"\node[%s] (s3) at (1.45,-0.55) {direct\\ $-\nabla G_\delta$\\ sum};" % sub)
    L.append(r"\begin{scope}[on background layer]\node[draw=black!50,line width=0.8pt,fill=black!4,rounded corners=2pt,fit=(St)(s1)(s2)(s3),inner sep=3pt] (S) {};\end{scope}")
    L.append(r"\draw[%s,line width=0.7pt,%s] (Ta.east) -| node[pos=0.68,left,font=%s,align=right]{$\mu_N=\sum_pw_p\delta_{\mathbf{x}_p}$} ($(S.east)+(0.3,0)$) -- (S.east);" % (ARR, rc, SM))
    L.append(r"\draw[%s,line width=0.7pt,%s] (S.west) -- ($(S.west)+(-0.3,0)$) |- node[pos=0.32,right,font=%s]{$\{\mathbf{E}_h(\mathbf{x}_p)\}$} (Ta.west);" % (ARR, rc, SM))
    L.append(r"\node[anchor=north,align=center,font=%s,inner sep=3pt] at (S.south) {$K_h$ and its evaluation depend on the method (Table~1)};" % SM)

    # (b) NEOPIC
    cx = 6.35
    top("Tb", cx)
    L.append(r"\node[draw=cneo,line width=0.9pt,fill=cneo!8,align=center,inner sep=3pt,minimum width=3.9cm,minimum height=1.15cm] (N) at (%.2f,-0.45) {\textbf{neural operator} $\mathbf{E}_\theta[\mu_N](\mathbf{x}_p)$\\[1pt]{%s learned map $\mu_N\mapsto\{\mathbf{E}_p\}$}\\{%s no mesh or tree; here NUFNO (Sec.~3)}};" % (cx, SM, SM))
    L.append(r"\draw[%s,line width=0.7pt,%s] (Tb.east) -| node[pos=0.68,left,font=%s,align=right]{$\mu_N=\sum_pw_p\delta_{\mathbf{x}_p}$} ($(N.east)+(0.3,0)$) -- (N.east);" % (ARR, rc, SM))
    L.append(r"\draw[%s,line width=0.7pt,%s] (N.west) -- ($(N.west)+(-0.3,0)$) |- node[pos=0.32,right,font=%s]{$\{\mathbf{E}_\theta(\mathbf{x}_p)\}$} (Tb.west);" % (ARR, rc, SM))
    L.append(r"\node[draw=black!45,dashed,rounded corners=2pt,align=center,font=%s,inner sep=2pt] (teach) at (%.2f,-2.15) {teachers: \textcolor{cpic}{PIC}, \textcolor{cpif}{PIF}, \textcolor{cbh!85!black}{Barnes--Hut}};" % (SM, cx))
    L.append(r"\draw[%s,black!55,dashed,line width=0.5pt] (teach.north) -- node[right,font=%s]{offline training} (N.south);" % (ARR, SM))
    L.append(r"\node[anchor=west,font=\fontsize{7.5}{9}\selectfont] at (-3.05,2.75) {(a) Particle--field method};")
    L.append(r"\node[anchor=west,font=\fontsize{7.5}{9}\selectfont] at (3.6,2.75) {(b) NEOPIC};")
    return PREAMBLE + r"\begin{tikzpicture}" + "\n" + "\n".join(L) + "\n" + r"\end{tikzpicture}" + "\n" + r"\end{document}" + "\n"


if __name__ == "__main__":
    import sys, os
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    open(os.path.join(out, "fig_nufno_schematic.tex"), "w").write(fig_nufno())
    open(os.path.join(out, "fig_neopic_loop.tex"), "w").write(fig_loop())
