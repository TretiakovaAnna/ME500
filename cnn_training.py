#!/usr/bin/env python3
"""
Train a 3D CNN on the LAMMPS snapshots (snap_x<xNi>_T<T>.lammpstrj) to classify
solid / liquid, then build a Ni-Cu phase diagram (SOLIDUS + LIQUIDUS curves)
from the CNN predictions and compare it with the MD-derived one.

Pipeline
  1. read every frame of every snap file
  2. voxelize atoms into a 2-channel (Ni, Cu) 3D density grid (periodic box)
  3. label each (xNi,T) point from results.csv using the MSD (same thresholds as plot_phase_diagram.py)
  4. cross-validation BY POINT (--kfold 5): every (x,T) point is predicted by a model that never saw it
  5. CNN solidus = temperature where P(solid) falls below 0.5
     CNN liquidus = T where P(liquid) rises  through 0.5  (-> liquid)
  6. plot CNN solidus/liquidus vs MD solidus/liquidus

Frame / file selection:
         --start-frame 2        skip the first 2 frames of each snap file
         --start-step 50000     skip frames with TIMESTEP < 50000
         --end-frame 6 --stride 2   use frames 2,4 only (after start)
         which (xNi, T) files are read is set by the limits block at the top of this file
         (XNI_*, T_*, START_FROM)

Usage:   python cnn_training.py                    (5-fold CV, honest out-of-sample phase diagram)
         python train_cnn.py --kfold 0          (single train/test split, faster)
         python train_cnn.py --epochs 60 --grid 24
Needs:   numpy pandas matplotlib torch
"""
import re, glob, os, argparse, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import torch
import torch.nn as nn


# ---------------- limits ----------------
XNI_MIN, XNI_MAX, XNI_STEP = 0.0, 1.0, 0.1  # Ni fraction range
T_MIN, T_MAX, T_STEP = 500, 2500, 25     # temperature range (K)
START_FROM = None                           # start here (xNi, T), e.g. ("1.0", 2200); None = use everything
# Grid order is xNi-major, T inner (same as the LAMMPS loop): START_FROM drops every

# ----------------------------------------

# build the grid (integer steps avoid float rounding problems)
_n_x = round((XNI_MAX - XNI_MIN) / XNI_STEP)
_xs = [f"{XNI_MIN + i * XNI_STEP:.1f}" for i in range(_n_x + 1)]
_Ts = list(range(T_MIN, T_MAX + 1, T_STEP))
_grid = [(x, T) for x in _xs for T in _Ts]
if START_FROM is not None:
    if START_FROM not in _grid:
        raise SystemExit(f"START_FROM {START_FROM} is not on the grid defined by the limits above")
    _grid = _grid[_grid.index(START_FROM):]
ALLOWED = {(round(float(x), 1), T) for x, T in _grid}

ap = argparse.ArgumentParser()
ap.add_argument("--snapdir", default="snaps")
ap.add_argument("--results", default="resultsMD.csv")
ap.add_argument("--grid", type=int, default=16, help="voxels per box edge")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--kfold", type=int, default=5, help="k-fold CV over (x,T) points; 0 = single split")
ap.add_argument("--test-frac", type=float, default=0.2, help="held-out fraction when --kfold 0")
ap.add_argument("--start-frame", type=int, default=0,
                help="skip the first N frames of every snap file (frame index, 0 = use all)")
ap.add_argument("--start-step", type=int, default=0,
                help="skip frames whose TIMESTEP is below this value (e.g. 25000)")
ap.add_argument("--end-frame", type=int, default=None,
                help="stop after this frame index (exclusive); default = to the end")
ap.add_argument("--stride", type=int, default=1, help="use every Nth frame after the start")
ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                help="auto = use the GPU only if a test run on it actually works")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--msd-solid", type=float, default=2.0)
ap.add_argument("--msd-liquid", type=float, default=10.0)
args = ap.parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)
G = args.grid
CLASSES = ["solid", "liquid"]

# ---------------------------------------------------------------- 1. read snapshots
def read_frames(fn):
    """Yield (step, pos[N,3], types[N], lo[3], hi[3]) for each frame of a LAMMPS custom dump."""
    with open(fn) as f:
        while True:
            line = f.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(f.readline())          # timestep value
            f.readline()                      # ITEM: NUMBER OF ATOMS
            n = int(f.readline())
            f.readline()                      # ITEM: BOX BOUNDS
            lo, hi = [], []
            for _ in range(3):
                a, b = f.readline().split()[:2]
                lo.append(float(a)); hi.append(float(b))
            cols = f.readline().split()[2:]   # ITEM: ATOMS id type x y z ...
            data = np.array([f.readline().split() for _ in range(n)], dtype=float)
            yield (step, data[:, [cols.index("x"), cols.index("y"), cols.index("z")]],
                   data[:, cols.index("type")].astype(int),
                   np.array(lo), np.array(hi))

def voxelize(pos, types, lo, hi):
    frac = (pos - lo) / (hi - lo)
    frac -= np.floor(frac)                    # wrap into the periodic box
    idx = np.minimum((frac * G).astype(int), G - 1)
    grid = np.zeros((2, G, G, G), np.float32)  # channel 0 = Ni (type 1), 1 = Cu (type 2)
    np.add.at(grid, (types - 1, idx[:, 0], idx[:, 1], idx[:, 2]), 1.0)
    return grid

# ---------------------------------------------------------------- 3. labels from results.csv
res = pd.read_csv(args.results).drop_duplicates(["xNi", "T"], keep="last")
msd_of = {(round(r.xNi, 1), int(r.T)): r.msd for r in res.itertuples()}

def label_of(msd):
    if msd < args.msd_solid:
        return 0  # solid
    elif msd > args.msd_liquid:
        return 1  # liquid
    else:
        raise ValueError(
            f"MSD={msd} falls into the unclassified intermediate range"
        )

X, y, pts = [], [], []
files = sorted(glob.glob(os.path.join(args.snapdir, "snap_x*_T*.lammpstrj")))
print(f"Found {len(files)} snapshot files")
for fn in files:
    m = re.search(
    r"snap_x(\d+)\.(\d+)_T(\d+)\.lammpstrj",
    os.path.basename(fn)
)
    if m is None:
        print("  cannot parse filename", fn, "- skipped")
        continue
    key = (round(float(f"{m.group(1)}.{m.group(2)}"), 1), int(m.group(3)))
    if key not in msd_of:
        print("  no results.csv row for", key, "- skipped")
        continue
    if key not in ALLOWED:
        continue
    n_kept = 0
    for i, (step, pos, types, lo, hi) in enumerate(read_frames(fn)):
        if i < args.start_frame or step < args.start_step:
            continue
        if args.end_frame is not None and i >= args.end_frame:
            break
        if (i - args.start_frame) % args.stride:
            continue
        X.append(voxelize(pos, types, lo, hi))
        y.append(label_of(msd_of[key]))
        pts.append(key)
        n_kept += 1
    if n_kept == 0:
        print("  no frames left in", os.path.basename(fn), "after frame filters")

if not X:
    raise SystemExit("No frames selected - loosen the limits block / --start-frame / --start-step")
X = np.stack(X); y = np.array(y); pts = np.array(pts)   # pts[:,0]=xNi, pts[:,1]=T
uniq = sorted(set(map(tuple, pts)))
print(f"{len(X)} frames from {len(uniq)} (x,T) points; "
      f"class counts {dict(zip(['solid', 'liquid'], map(int, np.bincount(y, minlength=2))))}")

# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def block(ci, co):
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, padding=1, padding_mode="circular"),  # periodic box
                nn.BatchNorm3d(co), nn.ReLU())
        self.features = nn.Sequential(
            block(2, 16), nn.MaxPool3d(2),
            block(16, 32), nn.MaxPool3d(2),
            block(32, 64),
            nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 2))
    def forward(self, x):
        return self.head(self.features(x))

def pick_device(req):
    """Use CUDA only if a real conv3d forward/backward works on it (old GPUs often fail)."""
    if req == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x = torch.randn(2, 2, 8, 8, 8, device="cuda", requires_grad=True)
                nn.Conv3d(2, 4, 3, padding=1).cuda()(x).sum().backward()
                torch.randperm(4, device="cuda")
                torch.cuda.synchronize()
            return "cuda"
        except Exception as e:
            print(f"GPU found but not usable with this PyTorch build ({type(e).__name__}) - using CPU")
    elif req == "cuda":
        print("No CUDA GPU available - using CPU")
    return "cpu"

device = pick_device(args.device)
print("Using device:", device)

def augment(xb):
    """Random periodic shift + random axis permutation/flip (cubic symmetry)."""
    out = []
    for x in xb:
        x = torch.roll(x, shifts=tuple(int(s) for s in np.random.randint(0, G, 3)), dims=(1, 2, 3))
        x = x.permute(0, *[int(p) + 1 for p in np.random.permutation(3)])
        for d in (1, 2, 3):
            if np.random.rand() < 0.5:
                x = torch.flip(x, dims=(d,))
        out.append(x)
    return torch.stack(out)

@torch.no_grad()
def predict_proba(model, Xnp):
    model.eval()
    out = []
    for i in range(0, len(Xnp), 128):
        xb = torch.tensor(Xnp[i:i + 128], device=device)
        out.append(torch.softmax(model(xb), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2))

def xent(P, yy):
    """Plain (unweighted) cross-entropy from softmax probabilities."""
    return float(-np.log(np.clip(P[np.arange(len(yy)), yy], 1e-9, None)).mean()) if len(yy) else float("nan")

def train(Xtr, ytr, Xte, yte):
    model = Net().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    cnt = np.bincount(ytr, minlength=2).astype(float)
    w = np.where(cnt > 0, len(ytr) / (2 * np.maximum(cnt, 1)), 0.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    Xtr_t, ytr_t = torch.tensor(Xtr, device=device), torch.tensor(ytr, device=device)
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t), device=device)
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            if len(idx) < 2:                   # BatchNorm needs >1 sample
                continue
            opt.zero_grad()
            loss = loss_fn(model(augment(Xtr_t[idx])), ytr_t[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        Ptr, Pte = predict_proba(model, Xtr), predict_proba(model, Xte)
        rec = dict(epoch=ep, train_loss=tot / len(Xtr),
                   train_acc=float((Ptr.argmax(1) == ytr).mean()),
                   heldout_loss=xent(Pte, yte),
                   heldout_acc=float((Pte.argmax(1) == yte).mean()) if len(Xte) else float("nan"))
        hist.append(rec)
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            print(f"    epoch {ep:3d}  loss {rec['train_loss']:.4f}  train acc {rec['train_acc']:.3f}  "
                  f"held-out loss {rec['heldout_loss']:.4f}  held-out acc {rec['heldout_acc']:.3f}")
    return model, hist

# ---------------------------------------------------------------- 4. train / predict
rng = np.random.default_rng(args.seed)
P = np.zeros((len(X), 2))
held = np.zeros(len(X), bool)
histories = []
order = rng.permutation(len(uniq))

if args.kfold and args.kfold > 1:
    folds = np.array_split(order, args.kfold)
else:
    n_test = max(1, int(round(args.test_frac * len(uniq))))
    folds = [order[:n_test]]

for k, f in enumerate(folds):
    fold_pts = {uniq[i] for i in f}
    te = np.array([tuple(p) in fold_pts for p in pts])
    print(f"\n--- fold {k + 1}/{len(folds)}: train {int((~te).sum())} frames, "
          f"held-out {int(te.sum())} frames ({len(fold_pts)} points)")
    model, hist = train(X[~te], y[~te], X[te], y[te])
    for h in hist:
        histories.append(dict(fold=k + 1, **h))
    P[te] = predict_proba(model, X[te])
    held |= te
    torch.save(model.state_dict(), f"cnn_phase_fold{k + 1}.pt")

if not (args.kfold and args.kfold > 1):          # single split: also predict training points
    P[~held] = predict_proba(model, X[~held])

conf = np.zeros((2, 2), int)
for t, p in zip(y[held], P[held].argmax(1)):
    conf[t, p] += 1
print("\nHeld-out confusion matrix (rows = MD label, cols = CNN prediction)")
print(pd.DataFrame(conf, index=CLASSES, columns=CLASSES))

# ---------------------------------------------------------------- training plots
hist_df = pd.DataFrame(histories)
hist_df.to_csv("training_history.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
folds_ids = sorted(hist_df.fold.unique())
for f in folds_ids:
    h = hist_df[hist_df.fold == f]
    ax[0].plot(h.epoch, h.train_loss, "-", alpha=0.6, label=f"fold {f} train")
    ax[0].plot(h.epoch, h.heldout_loss, "--", alpha=0.6, label=f"fold {f} held-out")
    ax[1].plot(h.epoch, h.train_acc, "-", alpha=0.6, label=f"fold {f} train")
    ax[1].plot(h.epoch, h.heldout_acc, "--", alpha=0.6, label=f"fold {f} held-out")
if len(folds_ids) > 1:
    m = hist_df.groupby("epoch")[["train_acc", "heldout_acc"]].mean()
    ax[1].plot(m.index, m.train_acc, "k-", lw=2.5, label="mean train")
    ax[1].plot(m.index, m.heldout_acc, "k--", lw=2.5, label="mean held-out")
ax[0].set_title("Loss (solid = train, dashed = held-out)"); ax[0].set_ylabel("cross-entropy")
ax[0].set_yscale("log")
ax[1].set_title("Frame accuracy (solid = train, dashed = held-out)"); ax[1].set_ylabel("accuracy")
ax[1].set_ylim(0, 1.02)
for a in ax[:2]:
    a.set_xlabel("epoch"); a.grid(alpha=0.3)
ax[1].legend(fontsize=7, ncol=2, loc="lower right")

cmn = conf / np.maximum(conf.sum(1, keepdims=True), 1)
im = ax[2].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax[2].text(j, i, f"{conf[i, j]}\n({cmn[i, j]:.0%})", ha="center", va="center",
                   color="white" if cmn[i, j] > 0.5 else "black")
ax[2].set_xticks(range(2)); ax[2].set_xticklabels(CLASSES)
ax[2].set_yticks(range(2)); ax[2].set_yticklabels(CLASSES)
ax[2].set_xlabel("CNN prediction"); ax[2].set_ylabel("MD label")
ax[2].set_title("Held-out confusion matrix"); fig.colorbar(im, ax=ax[2])
plt.tight_layout()
plt.savefig("NiCu_cnn_training.png", dpi=200)

# ---------------------------------------------------------------- point-level table
rows = []
for key in uniq:
    sel = np.all(pts == key, axis=1)
    p = P[sel].mean(0)
    rows.append(dict(
    xNi=key[0],
    T=key[1],
    md_label=CLASSES[label_of(msd_of[key])],
    cnn_label=CLASSES[int(p.argmax())],
    p_solid=p[0],
    p_liquid=p[1],
    held_out=bool(held[sel].all())
))
out = pd.DataFrame(rows)
out.to_csv("cnn_predictions.csv", index=False)
ho = out[out.held_out]
print(f"Point-level accuracy on held-out points: {np.mean(ho.md_label == ho.cnn_label):.3f} "
      f"({len(ho)} points)")

# ---------------------------------------------------------------- 5. solidus / liquidus
xs = np.sort(out.xNi.unique()); Ts = np.sort(out["T"].unique())

def cross(v, thr, falling=False, log=False):
    """First temperature where v (indexed by Ts) crosses thr, linearly interpolated."""
    for i in range(1, len(Ts)):
        a, b = v[i - 1], v[i]
        if np.isnan(a) or np.isnan(b):
            continue
        if falling:
            if a >= thr > b:
                return Ts[i - 1] + (Ts[i] - Ts[i - 1]) * (a - thr) / (a - b)
            if a < thr:
                return Ts[0]
        else:
            if a < thr <= b:
                if log:
                    a, b, thr_ = np.log(max(a, 1e-6)), np.log(b), np.log(thr)
                    return Ts[i - 1] + (Ts[i] - Ts[i - 1]) * (thr_ - a) / (b - a)
                return Ts[i - 1] + (Ts[i] - Ts[i - 1]) * (thr - a) / (b - a)
            if a >= thr:
                return Ts[0]
    return np.nan

def grid(df, col):
    g = np.full((len(Ts), len(xs)), np.nan)
    ti = {t: i for i, t in enumerate(Ts)}; xi = {x: j for j, x in enumerate(xs)}
    for r in df.itertuples():
        g[ti[r.T], xi[r.xNi]] = getattr(r, col)
    return g

G_ps, G_pl = grid(out, "p_solid"), grid(out, "p_liquid")
cnn_sol = np.array([cross(G_ps[:, j], 0.5, falling=True) for j in range(len(xs))])
cnn_liq = np.array([cross(G_pl[:, j], 0.5) for j in range(len(xs))])
both = ~np.isnan(cnn_sol) & ~np.isnan(cnn_liq)
cnn_sol[both] = np.minimum(cnn_sol[both], cnn_liq[both])    # solidus never above liquidus

msd_df = out[["xNi", "T"]].copy()
msd_df["msd"] = [msd_of[(x, int(t))] for x, t in zip(out.xNi, out["T"])]
G_msd = grid(msd_df, "msd")
md_sol = np.array([cross(G_msd[:, j], args.msd_solid, log=True) for j in range(len(xs))])
md_liq = np.array([cross(G_msd[:, j], args.msd_liquid, log=True) for j in range(len(xs))])

pd.DataFrame({"xNi": xs, "cnn_solidus_K": cnn_sol, "cnn_liquidus_K": cnn_liq,
              "md_solidus_K": md_sol, "md_liquidus_K": md_liq}) \
  .to_csv("cnn_phase_boundaries.csv", index=False)

for name, c, m in [("solidus", cnn_sol, md_sol), ("liquidus", cnn_liq, md_liq)]:
    ok = ~np.isnan(c) & ~np.isnan(m)
    if ok.any():
        print(f"CNN vs MD {name}: mean |dT| = {np.mean(np.abs(c[ok] - m[ok])):.0f} K over {ok.sum()} compositions")

# ---------------------------------------------------------------- 6. plots
dx = xs[1] - xs[0] if len(xs) > 1 else 0.1
dT = Ts[1] - Ts[0] if len(Ts) > 1 else 100
ext = [xs[0] - dx / 2, xs[-1] + dx / 2, Ts[0] - dT / 2, Ts[-1] + dT / 2]
cmap = ListedColormap(["#4c72b0", "#c44e52"])
ci = {c: i for i, c in enumerate(CLASSES)}
G_cnn = np.full_like(G_ps, np.nan); G_md = np.full_like(G_ps, np.nan)
for r in out.itertuples():
    G_cnn[list(Ts).index(r.T), list(xs).index(r.xNi)] = ci[r.cnn_label]
    G_md[list(Ts).index(r.T), list(xs).index(r.xNi)] = ci[r.md_label]

# main figure: phase diagram with solidus / liquidus
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.imshow(np.ma.masked_invalid(G_cnn), origin="lower", aspect="auto", extent=ext,
          cmap=cmap, vmin=0, vmax=1, alpha=0.25)
ax.plot(xs, md_sol, "k--s", mfc="none", label="MD solidus")
ax.plot(xs, md_liq, "r--^", mfc="none", label="MD liquidus")
ax.plot(xs, cnn_sol, "k-o", label="CNN solidus")
ax.plot(xs, cnn_liq, "r-^", label="CNN liquidus")
ax.plot([0, 1], [1358, 1728], "g*", ms=14, label="Exp. $T_m$ (Cu, Ni)")
ax.text(0.5, Ts[0] + 40, "SOLID", ha="center")
ax.text(0.5, Ts[-1] - 90, "LIQUID", ha="center")
ax.set_xlabel("x$_{Ni}$"); ax.set_ylabel("T (K)")
ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
ax.set_title("Ni-Cu phase diagram: CNN vs MD"
             + (f"  ({args.kfold}-fold CV, out-of-sample)" if args.kfold > 1 else ""))
ax.legend(fontsize=8, loc="center right")
plt.tight_layout()
plt.savefig("NiCu_cnn_phase_diagram.png", dpi=200)

# diagnostics figure
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for a, g, title in [(ax[0], G_md, "MD label (from MSD)"), (ax[1], G_cnn, "CNN prediction")]:
    a.imshow(np.ma.masked_invalid(g), origin="lower", aspect="auto", extent=ext, cmap=cmap, vmin=0, vmax=1)
    a.set_title(title)
im = ax[2].imshow(np.ma.masked_invalid(G_pl), origin="lower", aspect="auto", extent=ext,
                  cmap="coolwarm", vmin=0, vmax=1)
ax[2].set_title("CNN P(liquid)"); fig.colorbar(im, ax=ax[2])
for a in ax:
    a.set_xlabel("x$_{Ni}$"); a.set_ylabel("T (K)")
ax[0].plot([], [], "s", color="#4c72b0", label="solid")
ax[0].plot([], [], "s", color="#c44e52", label="liquid")
ax[0].legend(fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig("NiCu_cnn_diagnostics.png", dpi=200)
print("Saved NiCu_cnn_training.png, training_history.csv, NiCu_cnn_phase_diagram.png, NiCu_cnn_diagnostics.png, cnn_predictions.csv, cnn_phase_boundaries.csv")
