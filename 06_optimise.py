"""
06_optimise.py - find the LIGHTEST heat sink that keeps the chip at or below
85 degC, using the ML surrogate instead of FEA.

    minimise   mass(n_fins, t_fin, H_fin, t_base)
    subject to T_max <= 85 degC   (40 W chip, 25 degC air)
               fin gap >= 2 mm, all variables inside the trained ranges

TWO SCENARIOS
-------------
A. Constant h = 38 W/m^2K  (a single "typical fan" value, the common shortcut)
B. Real fan model (heatsink/airflow.py): the fan curve and the heat sink's
   pressure drop set the air flow; h comes from the Teertstra correlation; and
   the air warms up as it passes through, which we add as
        T_max = T_air_in + P * (R_th + 1 / (2 * rho * cp * Q))
   (the second term = mean air temperature rise; less flow -> hotter air).

HOW THE SEARCH WORKS
--------------------
The surrogate takes ~50 microseconds per design, so we simply evaluate a fine
grid of ~1.2 million designs (every fin count x 41 thicknesses x 61 heights x
41 base thicknesses) and keep the lightest one that meets 85 degC. With FEA
that would take ~3 days; here it takes well under a minute. The winner is then
re-checked with a real FEA run.

Run (from F:\\P1):  .venv\\Scripts\\python.exe 06_optimise.py
"""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from heatsink.design import (HeatSinkDesign, CHIP_POWER_W, AMBIENT_TEMP_C, MAX_CHIP_TEMP_C,
                             BASE_WIDTH_MM, HEATSINK_LENGTH_MM, DENSITY, MIN_FIN_GAP_MM)
from heatsink.airflow import h_from_fan, RHO
from heatsink.simulate import simulate

CP_AIR = 1007.0          # specific heat of air [J/(kg K)]
H_CONSTANT = 38.0        # scenario A
T_LIMIT = MAX_CHIP_TEMP_C

# ---- chart styling (same palette as 05) ------------------------------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5,
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
})

# ---------------------------------------------------------------------------
# 1. Surrogate
# ---------------------------------------------------------------------------
bundle = joblib.load("models/surrogate.joblib")
model = bundle["model"]
print(f"Surrogate: {bundle['name']}")


def predict_R(X, batch=20000):
    """R_th [K/W] for rows [n_fins, t_fin, H_fin, t_base, h]. Batched to save memory."""
    out = np.empty(len(X))
    for i in range(0, len(X), batch):
        out[i:i + batch] = np.exp(model.predict(X[i:i + batch]))
    return out


def mass_g(n, t, H, b):
    area_mm2 = BASE_WIDTH_MM * b + n * t * H
    return area_mm2 * HEATSINK_LENGTH_MM * 1e-9 * DENSITY * 1000


# ---------------------------------------------------------------------------
# 2. The design grid (same ranges as the training data)
# ---------------------------------------------------------------------------
T_FIN = np.round(np.linspace(1.0, 3.0, 41), 3)      # 0.05 mm steps
H_FIN = np.round(np.linspace(10.0, 40.0, 61), 3)    # 0.5 mm steps
T_BASE = np.round(np.linspace(3.0, 8.0, 41), 3)     # 0.125 mm steps
N_FINS = np.arange(4, 16)

t0 = time.perf_counter()
rows = []
for n in N_FINS:
    t, H, b = [g.ravel() for g in np.meshgrid(T_FIN, H_FIN, T_BASE, indexing="ij")]
    gap = (BASE_WIDTH_MM - n * t) / (n - 1)
    ok = gap >= MIN_FIN_GAP_MM
    t, H, b, gap = t[ok], H[ok], b[ok], gap[ok]
    nn = np.full_like(t, n)

    # Scenario A: constant h
    R_A = predict_R(np.column_stack([nn, t, H, b, np.full_like(t, H_CONSTANT)]))

    # Scenario B: h and flow from the fan (depend on n, t, H only, not on b)
    h_B, Q_B, V_B, dp_B = h_from_fan(nn, t, H)
    R_B = predict_R(np.column_stack([nn, t, H, b, h_B]))
    R_air = 1 / (2 * RHO * CP_AIR * Q_B)        # mean air temperature rise per watt

    rows.append(pd.DataFrame({
        "n_fins": nn.astype(int), "fin_thickness_mm": t, "fin_height_mm": H,
        "base_thickness_mm": b, "fin_gap_mm": gap, "mass_g": mass_g(n, t, H, b),
        "T_A_C": AMBIENT_TEMP_C + CHIP_POWER_W * R_A,
        "h_B": h_B, "Q_cfm_B": Q_B * 2118.88, "dp_B_Pa": dp_B,
        "T_B_C": AMBIENT_TEMP_C + CHIP_POWER_W * (R_B + R_air),
        "air_rise_B_C": CHIP_POWER_W * 2 * R_air,
    }))
grid = pd.concat(rows, ignore_index=True)
print(f"Evaluated {len(grid):,} designs x 2 scenarios in {time.perf_counter() - t0:.0f} s")
print(f"Fan model h range: {grid.h_B.min():.1f} - {grid.h_B.max():.1f} W/m2K "
      f"(surrogate trained on 10 - 80)")


# ---------------------------------------------------------------------------
# 3. Lightest feasible design: overall, and for each fin count
# ---------------------------------------------------------------------------
def lightest(df, T_col):
    feas = df[df[T_col] <= T_LIMIT]
    return feas.loc[feas["mass_g"].idxmin()] if len(feas) else None


per_n = []
for n in N_FINS:
    sub = grid[grid.n_fins == n]
    a, b_ = lightest(sub, "T_A_C"), lightest(sub, "T_B_C")
    per_n.append({"n_fins": n,
                  "min_mass_A_g": a.mass_g if a is not None else np.nan,
                  "min_mass_B_g": b_.mass_g if b_ is not None else np.nan})
per_n = pd.DataFrame(per_n)
opt_A, opt_B = lightest(grid, "T_A_C"), lightest(grid, "T_B_C")

Path("results").mkdir(exist_ok=True)
per_n.round(2).to_csv("results/06_min_mass_per_fin_count.csv", index=False)
print("\nLightest design meeting 85 C, for each fin count [g]:")
print(per_n.round(1).to_string(index=False))


# ---------------------------------------------------------------------------
# 4. Verify the optima with real FEA (the surrogate's answer must be checked)
# ---------------------------------------------------------------------------
def fea_check(row, h, air_rise):
    d = HeatSinkDesign(int(row.n_fins), float(row.fin_thickness_mm), float(row.fin_height_mm),
                       float(row.base_thickness_mm), float(h))
    r = simulate(d)
    return r["T_max_C"] + air_rise / 2, r["mass_g"]


baseline = HeatSinkDesign(10, 2.0, 30.0, 5.0, 25.0)
hb, Qb, _, dpb = h_from_fan(10, 2.0, 30.0)
air_b = float(CHIP_POWER_W / (RHO * CP_AIR * Qb))
T_base_fea, m_base = fea_check(pd.Series({"n_fins": 10, "fin_thickness_mm": 2.0,
                                          "fin_height_mm": 30.0, "base_thickness_mm": 5.0}),
                               float(hb), air_b)

TA_fea, mA_fea = fea_check(opt_A, H_CONSTANT, 0.0)
TB_fea, mB_fea = fea_check(opt_B, opt_B.h_B, opt_B.air_rise_B_C)

summary = pd.DataFrame([
    {"design": "Baseline (10 fins, 2 / 30 / 5 mm)", "n_fins": 10, "t_fin": 2.0, "H_fin": 30.0,
     "t_base": 5.0, "h": float(hb), "mass_g": m_base, "T_surrogate": np.nan, "T_FEA": T_base_fea},
    {"design": "Optimum A (constant h)", "n_fins": opt_A.n_fins, "t_fin": opt_A.fin_thickness_mm,
     "H_fin": opt_A.fin_height_mm, "t_base": opt_A.base_thickness_mm, "h": H_CONSTANT,
     "mass_g": opt_A.mass_g, "T_surrogate": opt_A.T_A_C, "T_FEA": TA_fea},
    {"design": "Optimum B (fan model)", "n_fins": opt_B.n_fins, "t_fin": opt_B.fin_thickness_mm,
     "H_fin": opt_B.fin_height_mm, "t_base": opt_B.base_thickness_mm, "h": opt_B.h_B,
     "mass_g": opt_B.mass_g, "T_surrogate": opt_B.T_B_C, "T_FEA": TB_fea},
])
summary.round(3).to_csv("results/06_optimum.csv", index=False)
print("\n=== Optimum designs (T includes air heating for the fan model) ===")
print(summary.round(2).to_string(index=False))
print(f"\nFan model, baseline: {Qb.item() * 2118.88:.1f} CFM, h = {hb.item():.1f}, "
      f"T = {T_base_fea:.1f} C, mass {m_base:.1f} g")
print(f"Fan model, optimum : {opt_B.Q_cfm_B:.1f} CFM, h = {opt_B.h_B:.1f}, "
      f"dp = {opt_B.dp_B_Pa:.1f} Pa, air rise {opt_B.air_rise_B_C:.1f} C, "
      f"gap {opt_B.fin_gap_mm:.2f} mm")
saving = 100 * (m_base - opt_B.mass_g) / m_base
print(f"Mass saving vs baseline: {saving:.1f} %  ({m_base:.0f} g -> {opt_B.mass_g:.0f} g)")
print(f"Surrogate vs FEA at optimum B: {opt_B.T_B_C:.2f} vs {TB_fea:.2f} C")
print("\nTo verify optimum B in ANSYS, set the design point to:")
print(f"  T_base = {opt_B.base_thickness_mm} mm, T_fin = {opt_B.fin_thickness_mm} mm, "
      f"H_fin = {opt_B.fin_height_mm} mm, N_fins = {int(opt_B.n_fins)}, "
      f"h = {opt_B.h_B:.2f} W/m2K")
print(f"  Expected ANSYS T_max (no air heating) = {TB_fea - opt_B.air_rise_B_C / 2:.2f} C")


# ---------------------------------------------------------------------------
# 5. Plots
# ---------------------------------------------------------------------------
# 5a. Minimum mass vs fin count, both scenarios.
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(per_n.n_fins, per_n.min_mass_A_g, color=BLUE, lw=2, marker="o", ms=5,
        markeredgecolor=SURFACE, label=f"Constant h = {H_CONSTANT:.0f} W/m²K")
ax.plot(per_n.n_fins, per_n.min_mass_B_g, color=ORANGE, lw=2, marker="o", ms=5,
        markeredgecolor=SURFACE, label="Real fan (flow, h and air heating)")
notes = []
for col, c, lab in [("min_mass_A_g", BLUE, "Constant h"), ("min_mass_B_g", ORANGE, "Real fan")]:
    s = per_n.dropna(subset=[col])
    k = s[col].idxmin()
    ax.scatter([s.n_fins[k]], [s[col][k]], s=140, facecolor="none", edgecolor=c, lw=2, zorder=5)
    notes.append(f"{lab}: best = {int(s.n_fins[k])} fins, {s[col][k]:.1f} g")
ax.text(0.98, 0.70, "\n".join(notes) + "\n(circled; 4 fins is too few: 99 g)",
        transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=9.5, linespacing=1.6)
ax.set_ylim(40, 105)
ax.set_xticks(N_FINS)
ax.set_xlabel("Number of fins")
ax.set_ylabel("Lightest design that keeps the chip ≤ 85 °C [g]")
ax.set_title("Optimum fin count: constant h vs a real fan", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, loc="upper right", labelcolor=INK2)
fig.tight_layout()
fig.savefig("results/06_min_mass_vs_fins.png", dpi=150)

# 5b. Pareto front (fan model): every design, the best trade-off, the optimum.
g = grid.sort_values("mass_g")
front = g[g["T_B_C"] <= g["T_B_C"].cummin()]          # nothing lighter is cooler
sample = grid.sample(min(25000, len(grid)), random_state=0)
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(sample.mass_g, sample.T_B_C, s=3, color=GRID, label="Designs evaluated (sample)",
           rasterized=True)
ax.plot(front.mass_g, front.T_B_C, color=BLUE, lw=2, label="Pareto front (best trade-off)")
ax.axhline(T_LIMIT, color=MUTED, lw=1, ls="--")
ax.text(grid.mass_g.max(), T_LIMIT, "85 °C limit ", ha="right", va="bottom", color=INK2, fontsize=9.5)
ax.scatter([opt_B.mass_g], [TB_fea], s=70, color=ORANGE, edgecolor=SURFACE, linewidth=1.5,
           zorder=5, label=f"Optimum: {opt_B.mass_g:.0f} g (FEA-verified)")
ax.scatter([m_base], [T_base_fea], s=70, color=INK2, marker="s", edgecolor=SURFACE,
           linewidth=1.5, zorder=5, label=f"Baseline: {m_base:.0f} g")
ax.set_ylim(35, 160)
ax.set_xlabel("Heat sink mass [g]")
ax.set_ylabel("Chip temperature at 40 W [°C]")
ax.set_title("Mass vs temperature with a real fan", loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, loc="upper right", labelcolor=INK2, markerscale=1)
fig.tight_layout()
fig.savefig("results/06_pareto.png", dpi=150)
print("\nPlots saved: results/06_min_mass_vs_fins.png, results/06_pareto.png")
