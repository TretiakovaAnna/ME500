import os, sys, random, subprocess
from concurrent.futures import ThreadPoolExecutor

LMP = os.environ.get("LMP", "lmp")          # path to lmp.exe if not on PATH
INPUT = "testcuni.in"                       # your LAMMPS input file
NJOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 1

# ---------------- limits ----------------
XNI_MIN, XNI_MAX, XNI_STEP = 0.0, 1.0, 0.1  # Ni fraction range
T_MIN, T_MAX, T_STEP = 1800, 2500, 100       # temperature range (K)
START_FROM = ("1.0", 2200)                  # resume here (xNi, T); set to None to run everything
# ----------------------------------------

os.makedirs("logs", exist_ok=True)
os.makedirs("snaps", exist_ok=True)
if not os.path.exists("results.csv"):
    with open("results.csv", "w") as f:
        f.write("xNi,T,pe_per_atom,vol_per_atom,frac_fcc,msd\n")

# points already finished
done = set()
with open("results.csv") as f:
    next(f)
    for line in f:
        p = line.strip().split(",")
        if len(p) >= 2:
            done.add((f"{float(p[0]):.1f}", int(float(p[1]))))

# build the full grid (integer steps avoid float rounding problems)
n_x = round((XNI_MAX - XNI_MIN) / XNI_STEP)
xs = [f"{XNI_MIN + i * XNI_STEP:.1f}" for i in range(n_x + 1)]
Ts = list(range(T_MIN, T_MAX + 1, T_STEP))
grid = [(x, T) for x in xs for T in Ts]

# resume: drop everything before the start point
if START_FROM is not None:
    grid = grid[grid.index(START_FROM):]

points = [pt for pt in grid if pt not in done]

def run(pt):
    x, T = pt
    print(f"Running xNi={x}  T={T}", flush=True)
    subprocess.run([LMP, "-in", INPUT, "-var", "xNi", x, "-var", "T", str(T),
                    "-var", "seed", str(random.randint(1, 10**6)),
                    "-log", f"logs/log_x{x}_T{T}.lammps", "-screen", "none"], check=False)

print(f"{len(points)} runs to do")
with ThreadPoolExecutor(NJOBS) as ex:
    list(ex.map(run, points))
print("Done.")