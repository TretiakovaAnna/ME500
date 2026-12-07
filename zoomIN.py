#!/usr/bin/env python3
"""
Re-draw the Ni-Cu phase diagram (CNN vs MD solidus/liquidus) WITHOUT retraining.

Reads the files written by train_cnn.py:
    cnn_phase_boundaries.csv   (xNi, cnn_solidus_K, cnn_liquidus_K, md_solidus_K, md_liquidus_K)
    cnn_predictions.csv        (xNi, T, md_label, cnn_label, p_solid, p_mixed, p_liquid, held_out)

Examples
    python replot_phase_diagram.py                         # full diagram + auto zoom on the boundary
    python replot_phase_diagram.py --zoom-x 0.3 0.7        # zoom to middle compositions
    python replot_phase_diagram.py --zoom-x 0.4 0.6 --zoom-T 1300 1700
    python replot_phase_diagram.py --points --curves cnn   # show grid points, CNN curves only
    python replot_phase_diagram.py --no-zoom --no-bg       # single clean panel
    python replot_phase_diagram.py --detail                # HIGH zoom: solidus + liquidus panels + CNN-MD difference
    python replot_phase_diagram.py --detail --pad 15 --zoom-x 0.2 0.8
    python replot_phase_diagram.py --show                  # open an interactive window
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
ap = argparse.ArgumentParser()
ap.add_argument("--boundaries", default="cnn_phase_boundaries.csv")
ap.add_argument("--predictions", default="cnn_predictions.csv")
ap.add_argument("--out", default=None, help="output file (default depends on mode)")
ap.add_argument("--zoom-x", nargs=2, type=float, default=None, metavar=("XMIN", "XMAX"),
                help="composition range of the zoom panel")
ap.add_argument("--zoom-T", nargs=2, type=float, default=None, metavar=("TMIN", "TMAX"),
                help="temperature range of the zoom panel (default: auto from the curves)")
ap.add_argument("--pad", type=float, default=None,
                help="K of padding for the auto T zoom (default 75, or 25 with --detail)")
ap.add_argument("--detail", action="store_true",
                help="high-zoom figure: full | solidus zoom | liquidus zoom | CNN-MD difference")
ap.add_argument("--no-zoom", action="store_true", help="draw only the full diagram")
ap.add_argument("--no-bg", action="store_true", help="no coloured phase background")
ap.add_argument("--no-exp", action="store_true", help="hide experimental Tm stars")
ap.add_argument("--points", action="store_true", help="show the simulated (x,T) grid points, coloured by CNN label")
ap.add_argument("--curves", choices=["both", "cnn", "md"], default="both")
ap.add_argument("--title", default="Ni-Cu phase diagram: CNN vs MD")
ap.add_argument("--dpi", type=int, default=200)
ap.add_argument("--show", action="store_true", help="open an interactive window (zoom with the toolbar)")
args = ap.parse_args()
if args.pad is None:
    args.pad = 25.0 if args.detail else 75.0
if args.out is None:
    args.out = "NiCu_phase_diagram_detail.png" if args.detail else "NiCu_phase_diagram_zoom.png"

if not args.show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------- load
b = pd.read_csv(args.boundaries).sort_values("xNi")
pr = pd.read_csv(args.predictions)
xs = np.sort(pr.xNi.unique()); Ts = np.sort(pr["T"].unique())
dx = xs[1] - xs[0] if len(xs) > 1 else 0.1
dT = Ts[1] - Ts[0] if len(Ts) > 1 else 100
ext = [xs[0] - dx / 2, xs[-1] + dx / 2, Ts[0] - dT / 2, Ts[-1] + dT / 2]

CLASSES = {"solid": 0, "mixed": 1, "liquid": 2}
cmap = ListedColormap(["#4c72b0", "#dd8452", "#c44e52"])
G = np.full((len(Ts), len(xs)), np.nan)
xi = {x: j for j, x in enumerate(xs)}; ti = {t: i for i, t in enumerate(Ts)}
for r in pr.itertuples():
    G[ti[r.T], xi[r.xNi]] = CLASSES[r.cnn_label]

# ---------------------------------------------------------------- drawing
def draw(ax):
    if not args.no_bg:
        ax.imshow(np.ma.masked_invalid(G), origin="lower", aspect="auto", extent=ext,
                  cmap=cmap, vmin=0, vmax=2, alpha=0.25)
    if args.points:
        X, T = np.meshgrid(xs, Ts)
        ok = ~np.isnan(G)
        ax.scatter(X[ok], T[ok], c=G[ok], cmap=cmap, vmin=0, vmax=2, s=18,
                   edgecolors="k", linewidths=0.3, zorder=3)
    if args.curves in ("both", "md"):
        ax.plot(b.xNi, b.md_solidus_K, "k--s", mfc="none", label="MD solidus")
        ax.plot(b.xNi, b.md_liquidus_K, "r--^", mfc="none", label="MD liquidus")
    if args.curves in ("both", "cnn"):
        ax.plot(b.xNi, b.cnn_solidus_K, "k-o", label="CNN solidus")
        ax.plot(b.xNi, b.cnn_liquidus_K, "r-^", label="CNN liquidus")
    if not args.no_exp:
        ax.plot([0, 1], [1358, 1728], "g*", ms=14, label="Exp. $T_m$ (Cu, Ni)")
    ax.set_xlabel("x$_{Ni}$"); ax.set_ylabel("T (K)")

# curves used to pick an automatic zoom window
def window(cols, zx, pad):
    sub = b[(b.xNi >= zx[0] - 1e-9) & (b.xNi <= zx[1] + 1e-9)]
    vals = sub[cols].to_numpy(float).ravel()
    vals = vals[np.isfinite(vals)]
    return (vals.min() - pad, vals.max() + pad) if len(vals) else (ext[2], ext[3])

zx = tuple(args.zoom_x) if args.zoom_x else (ext[0], ext[1])

def draw_boundary_zoom(ax, kind, color):
    """High zoom on ONE boundary (solidus or liquidus): MD vs CNN, difference shaded."""
    md, cnn = f"md_{kind}_K", f"cnn_{kind}_K"
    win = tuple(args.zoom_T) if args.zoom_T else window([md, cnn], zx, args.pad)
    ax.fill_between(b.xNi, b[md], b[cnn], color=color, alpha=0.2, label="CNN - MD difference")
    ax.plot(b.xNi, b[md], color + "--s", mfc="none", label=f"MD {kind}")
    ax.plot(b.xNi, b[cnn], color + "-o", label=f"CNN {kind}")
    first = True
    for T in Ts:                                  # simulated temperatures
        if win[0] <= T <= win[1]:
            ax.axhline(T, color="gray", lw=0.7, ls=":", label="simulated T grid" if first else None)
            first = False
    ax.set_xlim(*zx); ax.set_ylim(*win)
    ax.set_xlabel("x$_{Ni}$"); ax.set_ylabel("T (K)")
    ax.set_title(f"Zoom: {kind}  ({win[0]:.0f}-{win[1]:.0f} K)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="best")

if args.detail:
    fig = plt.figure(figsize=(17, 8))
    gs = fig.add_gridspec(2, 3)
    axf = fig.add_subplot(gs[:, 0])
    axs = fig.add_subplot(gs[0, 1]); axl = fig.add_subplot(gs[0, 2])
    axr = fig.add_subplot(gs[1, 1:])

    zT_full = tuple(args.zoom_T) if args.zoom_T else window(cols_all := ["cnn_solidus_K", "cnn_liquidus_K", "md_solidus_K", "md_liquidus_K"], zx, args.pad)
    draw(axf)
    axf.set_xlim(ext[0], ext[1]); axf.set_ylim(ext[2], ext[3])
    axf.add_patch(Rectangle((zx[0], zT_full[0]), zx[1] - zx[0], zT_full[1] - zT_full[0],
                            fill=False, ec="k", ls=":", lw=1.2))
    axf.set_title("Full diagram"); axf.legend(fontsize=7, loc="lower right")

    draw_boundary_zoom(axs, "solidus", "k")
    draw_boundary_zoom(axl, "liquidus", "r")

    # CNN - MD difference
    d_sol = (b.cnn_solidus_K - b.md_solidus_K).to_numpy(float)
    d_liq = (b.cnn_liquidus_K - b.md_liquidus_K).to_numpy(float)
    mae = lambda d: np.nanmean(np.abs(d)) if np.isfinite(d).any() else float("nan")
    axr.axhspan(-dT / 2, dT / 2, color="gray", alpha=0.15,
                label=f"+/-{dT / 2:.0f} K (half the simulated T step)")
    axr.axhline(0, color="k", lw=0.8)
    axr.plot(b.xNi, d_sol, "k-o", label=f"solidus   mean |dT| = {mae(d_sol):.0f} K")
    axr.plot(b.xNi, d_liq, "r-^", label=f"liquidus  mean |dT| = {mae(d_liq):.0f} K")
    axr.set_xlim(*zx)
    axr.set_xlabel("x$_{Ni}$"); axr.set_ylabel("CNN - MD (K)")
    axr.set_title("Difference between CNN and MD boundaries")
    axr.grid(alpha=0.25); axr.legend(fontsize=8, loc="best")
    fig.suptitle(args.title)
elif args.no_zoom:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    draw(ax)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.text(0.5, Ts[0] + 40, "SOLID", ha="center")
    ax.text(0.5, Ts[-1] - 90, "LIQUID", ha="center")
    ax.legend(fontsize=8, loc="center right")
    ax.set_title(args.title)
else:
    zT = tuple(args.zoom_T) if args.zoom_T else window(
        {"both": ["cnn_solidus_K", "cnn_liquidus_K", "md_solidus_K", "md_liquidus_K"],
         "cnn": ["cnn_solidus_K", "cnn_liquidus_K"],
         "md": ["md_solidus_K", "md_liquidus_K"]}[args.curves], zx, args.pad)
    fig, (ax, axz) = plt.subplots(1, 2, figsize=(14, 5.5))
    draw(ax)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.add_patch(Rectangle((zx[0], zT[0]), zx[1] - zx[0], zT[1] - zT[0],
                           fill=False, ec="k", ls=":", lw=1.2))
    ax.text(0.5, Ts[0] + 40, "SOLID", ha="center")
    ax.text(0.5, Ts[-1] - 90, "LIQUID", ha="center")
    ax.set_title("Full diagram")
    draw(axz)
    axz.set_xlim(*zx); axz.set_ylim(*zT)
    axz.grid(alpha=0.3)
    axz.set_title(f"Zoom: x = {zx[0]:.2f}-{zx[1]:.2f}, T = {zT[0]:.0f}-{zT[1]:.0f} K")
    axz.legend(fontsize=8, loc="best")
    fig.suptitle(args.title)

plt.tight_layout()
plt.savefig(args.out, dpi=args.dpi)
print(f"Saved {args.out}")
if args.show:
    plt.show()