"""
03_make_design_points.py - create the list of designs ANSYS will simulate.

WHAT THIS DOES
--------------
1. Uses Latin Hypercube Sampling (LHS) to pick design combinations that cover
   the whole design space evenly.
2. Throws away designs that can't exist (fins too crowded).
3. Saves a CSV you paste straight into the ANSYS Workbench
   "Table of Design Points".
4. Draws a plot of the samples (nice slide: "how I chose my training designs").

WHY LHS?  (see docs/LEARNING_GUIDE.md and docs/ANSYS_WORKFLOW.md)
Split each input range into N equal slices, use every slice exactly once.
-> even coverage, no clumps, no holes, far fewer runs than a grid.

Run (from the F:\\P1 folder):  .venv\\Scripts\\python.exe 03_make_design_points.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from heatsink.design import HeatSinkDesign

# ---------------------------------------------------------------------------
# SETTINGS - change these if you want more/fewer designs or different ranges.
# ---------------------------------------------------------------------------
N_DESIGNS = 200     # how many valid designs we want for ANSYS
SEED = 42           # fixes the random numbers -> same table every time (reproducible)

# name in our code : (low, high, ANSYS parameter name)
RANGES = {
    "n_fins":            (4,    15,  "N_fins"),
    "fin_thickness_mm":  (1.0,  3.0, "T_fin"),
    "fin_height_mm":     (10.0, 40.0, "H_fin"),
    "base_thickness_mm": (3.0,  8.0, "T_base"),
    "h_conv":            (10.0, 80.0, "h_conv"),
}

# ---------------------------------------------------------------------------
# 1. Latin Hypercube samples in the unit cube [0, 1]^5
#    About 6% of designs get rejected in step 3 (fins too crowded), so we ask
#    for 10% extra. Keeping the oversampling SMALL matters: the "every slice
#    used once" property only holds for the full set, so the fewer we throw
#    away, the closer the final set stays to a true Latin Hypercube.
#    optimization="random-cd" shuffles points to spread them even more evenly
#    (it minimises the "centred discrepancy", a measure of clumpiness).
# ---------------------------------------------------------------------------
sampler = qmc.LatinHypercube(d=len(RANGES), seed=SEED, optimization="random-cd")
unit_samples = sampler.random(n=int(1.1 * N_DESIGNS))   # shape (220, 5), values 0..1

# ---------------------------------------------------------------------------
# 2. Scale 0..1 -> real ranges:  value = low + u * (high - low)
#    qmc.scale does exactly that for every column at once.
# ---------------------------------------------------------------------------
lows = [r[0] for r in RANGES.values()]
highs = [r[1] for r in RANGES.values()]
samples = qmc.scale(unit_samples, lows, highs)
df = pd.DataFrame(samples, columns=list(RANGES.keys()))

# Fin count must be a whole number. Rounding 3.5..15.5 gives each integer
# 4..15 an equal share, so we sample from 3.5 to 15.5 before rounding.
df["n_fins"] = np.round(3.5 + unit_samples[:, 0] * 12).astype(int).clip(4, 15)

# Round dimensions to 0.01 mm (realistic manufacturing precision, tidy table).
for col in ["fin_thickness_mm", "fin_height_mm", "base_thickness_mm"]:
    df[col] = df[col].round(2)
df["h_conv"] = df["h_conv"].round(1)

# ---------------------------------------------------------------------------
# 3. Keep only designs that can physically exist.
# ---------------------------------------------------------------------------
def is_valid(row) -> bool:
    d = HeatSinkDesign(int(row.n_fins), row.fin_thickness_mm, row.fin_height_mm,
                       row.base_thickness_mm, row.h_conv)
    try:
        d.check_valid()
        return True
    except ValueError:
        return False

valid_mask = df.apply(is_valid, axis=1)
print(f"Sampled {len(df)} designs, {valid_mask.sum()} valid, "
      f"{(~valid_mask).sum()} rejected (fins too crowded).")
df = df[valid_mask].head(N_DESIGNS).reset_index(drop=True)

# Put our hand-checked baseline design first (DP0), so the first ANSYS run is
# one we already know the answer to (Python FEA: 68.8 C).
baseline = pd.DataFrame([{"n_fins": 10, "fin_thickness_mm": 2.0, "fin_height_mm": 30.0,
                          "base_thickness_mm": 5.0, "h_conv": 25.0}])
df = pd.concat([baseline, df], ignore_index=True)

# Helpful extra columns (NOT pasted into ANSYS): gap and pitch.
df["fin_gap_mm"] = (60.0 - df.n_fins * df.fin_thickness_mm) / (df.n_fins - 1)
df["fin_pitch_mm"] = df.fin_gap_mm + df.fin_thickness_mm

# ---------------------------------------------------------------------------
# 4. Save. Two files:
#    - design_points_full.csv  : everything, for our records
#    - ansys_paste_table.csv   : ONLY the 5 input columns, in ANSYS parameter order
# ---------------------------------------------------------------------------
out = Path("data")
out.mkdir(exist_ok=True)
df.index.name = "design_point"
df.to_csv(out / "design_points_full.csv")

ansys_cols = {k: v[2] for k, v in RANGES.items()}
df[list(ansys_cols)].rename(columns=ansys_cols).to_csv(out / "ansys_paste_table.csv", index=False)

print(f"Saved {len(df)} designs (baseline + {len(df) - 1} LHS):")
print(f"  {out / 'design_points_full.csv'}")
print(f"  {out / 'ansys_paste_table.csv'}   <- paste this into ANSYS")
print("\nFirst 5 rows:")
print(df.head().to_string())

# ---------------------------------------------------------------------------
# 5. Plot: every pair of inputs against each other. Even scatter = good coverage.
# ---------------------------------------------------------------------------
cols = list(RANGES.keys())
labels = ["Fins [-]", "Fin t [mm]", "Fin H [mm]", "Base t [mm]", "h [W/m²K]"]
n = len(cols)
fig, axes = plt.subplots(n, n, figsize=(11, 11))
for i in range(n):
    for j in range(n):
        ax = axes[i, j]
        if i == j:
            # Diagonal: histogram of one input (should be roughly flat for LHS).
            ax.hist(df[cols[i]], bins=12, color="tab:blue", alpha=0.7)
            ax.set_yticks([])           # counts axis would be confusing next to the scatters
        else:
            ax.scatter(df[cols[j]], df[cols[i]], s=6, color="tab:blue")
            if j > 0:
                ax.set_yticklabels([])
        if i == n - 1:
            ax.set_xlabel(labels[j])
        else:
            ax.set_xticklabels([])
        if j == 0:
            ax.set_ylabel(labels[i])
fig.suptitle(f"Latin Hypercube design of experiments: {len(df)} heat sink designs")
fig.tight_layout()
Path("results").mkdir(exist_ok=True)
fig.savefig("results/03_lhs_design_points.png", dpi=130)
print("\nPlot saved to results/03_lhs_design_points.png")
