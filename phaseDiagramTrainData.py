#!/usr/bin/env python3
"""
Build a Ni-Cu phase diagram from the LAMMPS results.csv.

Classification (per x,T point) uses the mean-squared displacement (MSD) over the
production run: Points in between are labelled 'mixed' (partially molten) ask chapman if this should be broken down further?.
Also writes phase_labels.csv, usable as CNN training labels.

Usage: python plot_phase_diagram.py [results.csv]
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap

MSD_SOLID = 2.0    # A^2: below -> solid
MSD_LIQUID = 10.0  # A^2: above -> liquid % ask chapman for what values he thinks are best for this. potential dependent,look at rdf find the python package for this

fn = sys.argv[1] if len(sys.argv) > 1 else "resultsMD.csv"
df = pd.read_csv(fn).drop_duplicates(["xNi", "T"], keep="last")
df["xNi"] = df["xNi"].round(2)

xs = np.sort(df["xNi"].unique())
Ts = np.sort(df["T"].unique())
grid = lambda col: (df.pivot(index="T", columns="xNi", values=col)
                      .reindex(index=Ts, columns=xs).values)
MSD, FCC = grid("msd"), grid("frac_fcc")

# ---- labels: 0 = solid, 1 = mixed, 2 = liquid ----
labels = np.full(MSD.shape, 1)
labels[MSD < MSD_SOLID] = 0
labels[MSD > MSD_LIQUID] = 2
labels = np.where(np.isnan(MSD), -1, labels)

out = df[["xNi", "T"]].copy()
lab_map = {0: "solid", 1: "mixed", 2: "liquid"}
out["label"] = [lab_map[labels[list(Ts).index(t), list(xs).index(x)]]
                for x, t in zip(out["xNi"], out["T"])]
out.to_csv("phase_labels.csv", index=False)

# ---- solidus / liquidus: interpolate where MSD crosses thresholds (log scale) ----
def crossing(msd_col, thr):
    for i in range(1, len(Ts)):
        a, b = msd_col[i - 1], msd_col[i]
        if np.isnan(a) or np.isnan(b):
            continue
        if a < thr <= b:
            la, lb, lt = np.log(max(a, 1e-6)), np.log(b), np.log(thr)
            return Ts[i - 1] + (Ts[i] - Ts[i - 1]) * (lt - la) / (lb - la)
        if a >= thr:           # already above at the lowest T
            return Ts[0]
    return np.nan

solidus = np.array([crossing(MSD[:, j], MSD_SOLID) for j in range(len(xs))])
liquidus = np.array([crossing(MSD[:, j], MSD_LIQUID) for j in range(len(xs))])
pd.DataFrame({"xNi": xs, "solidus_K": solidus, "liquidus_K": liquidus}) \
  .to_csv("phase_boundaries.csv", index=False)

# ---- plotting ----
dx = (xs[1] - xs[0]) if len(xs) > 1 else 0.1
dT = (Ts[1] - Ts[0]) if len(Ts) > 1 else 100
ext = [xs[0] - dx / 2, xs[-1] + dx / 2, Ts[0] - dT / 2, Ts[-1] + dT / 2]

fig, ax = plt.subplots(1, 3, figsize=(17, 5))

im = ax[0].imshow(np.clip(MSD, 1e-2, None), origin="lower", aspect="auto", extent=ext,
                  cmap="viridis", norm=LogNorm(vmin=1e-1, vmax=1e2))
ax[0].set_title("MSD over production run (A$^2$)")
fig.colorbar(im, ax=ax[0])

im = ax[1].imshow(FCC, origin="lower", aspect="auto", extent=ext, cmap="magma", vmin=0, vmax=1)
ax[1].set_title("Fraction of FCC atoms (CNA)")
fig.colorbar(im, ax=ax[1])

cmap = ListedColormap(["#4c72b0", "#dd8452", "#c44e52"])
ax[2].imshow(np.ma.masked_less(labels, 0), origin="lower", aspect="auto", extent=ext,
             cmap=cmap, vmin=0, vmax=2, alpha=0.35)
ax[2].plot(xs, solidus, "ko-", label="Solidus (MD)")
ax[2].plot(xs, liquidus, "r^-", label="Liquidus (MD)")
# experimental melting points of the pure elements
ax[2].plot([0, 1], [1358, 1728], "g*", ms=14, label="Exp. $T_m$ (pure Cu, Ni)")
ax[2].text(0.5, Ts[0] + 40, "SOLID  (fcc solid solution)", ha="center")
ax[2].text(0.5, Ts[-1] - 90, "LIQUID", ha="center")
ax[2].set_title("Ni-Cu phase diagram from MD")
ax[2].legend(loc="center right", fontsize=8)

for a in ax:
    a.set_xlabel("x$_{Ni}$")
    a.set_ylabel("T (K)")
    a.set_xlim(ext[0], ext[1])
    a.set_ylim(ext[2], ext[3])

plt.tight_layout()
plt.savefig("NiCu_phase_diagram.png", dpi=200)
print("Saved NiCu_phase_diagram.png, phase_labels.csv, phase_boundaries.csv")
