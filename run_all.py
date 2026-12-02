import os, sys, random, subprocess
from concurrent.futures import ThreadPoolExecutor

LMP = os.environ.get("LMP", "lmp")          # path to lmp.exe if not on PATH
INPUT = "testcuni.in"                       # your LAMMPS input file
NJOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 1

os.makedirs("logs", exist_ok=True)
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

points = [(f"{i/10:.1f}", T) for i in range(11) for T in range(500, 1801, 100)
          if (f"{i/10:.1f}", T) not in done]

def run(pt):
    x, T = pt
    print(f"Running xNi={x}  T={T}", flush=True)
    subprocess.run([LMP, "-in", INPUT, "-var", "xNi", x, "-var", "T", str(T),
                    "-var", "seed", str(random.randint(1, 10**6)),
                    "-log", f"logs/log_x{x}_T{T}.lammps", "-screen", "none"], check=False)

with ThreadPoolExecutor(NJOBS) as ex:
    list(ex.map(run, points))
print("Done.")