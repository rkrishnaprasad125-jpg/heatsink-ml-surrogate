"""
02_simulate_one_heatsink.py - simulate ONE realistic heat sink and plot it.

This is exactly what a thermal engineer would do in ANSYS Icepak or similar:
pick a design, run it, check whether the chip stays below its limit.

Run (from the F:\\P1 folder):  .venv\\Scripts\\python.exe 02_simulate_one_heatsink.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from heatsink.design import HeatSinkDesign, CHIP_POWER_W, MAX_CHIP_TEMP_C
from heatsink.simulate import simulate

# A typical fan-cooled aluminium heat sink.
design = HeatSinkDesign(
    n_fins=10,
    fin_thickness_mm=2.0,
    fin_height_mm=30.0,
    base_thickness_mm=5.0,
    h_conv=25.0,
)

res = simulate(design, return_fields=True)

print("=== One heat sink simulation ===")
print(design)
print(f"Fin gap                 : {design.fin_gap_mm():.2f} mm")
print(f"Mesh nodes              : {res['n_nodes']}")
print(f"Max chip temperature    : {res['T_max_C']:.2f} C  (limit {MAX_CHIP_TEMP_C} C)")
print(f"Thermal resistance R_th : {res['R_th_K_per_W']:.4f} K/W")
print(f"Mass                    : {res['mass_g']:.1f} g")
print(f"Energy balance error    : {res['energy_balance_error_pct']:.4f} %  (should be ~0)")
print(f"Time for this simulation: {res['solve_time_s']:.2f} s")
print("Chip is", "SAFE" if res["T_max_C"] <= MAX_CHIP_TEMP_C else "TOO HOT")

# ---- temperature map ----
mesh, T = res["mesh"], res["T_field"]
Path("results").mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(8, 5))
# tripcolor colours each triangle by temperature; x, y converted to mm for display.
tpc = ax.tripcolor(mesh.p[0] * 1e3, mesh.p[1] * 1e3, mesh.t.T, T,
                   shading="gouraud", cmap="inferno")
fig.colorbar(tpc, ax=ax, label="Temperature [°C]")
ax.set_aspect("equal")
ax.set_xlabel("x [mm]")
ax.set_ylabel("y [mm]")
ax.set_title(f"{design.n_fins} fins, h = {design.h_conv} W/m²K, P = {CHIP_POWER_W} W  ->  "
             f"T_max = {res['T_max_C']:.1f} °C")
fig.tight_layout()
fig.savefig("results/02_heatsink_temperature.png", dpi=150)

# ---- the mesh itself (zoom on one corner so triangles are visible) ----
fig, ax = plt.subplots(figsize=(6, 5))
ax.triplot(mesh.p[0] * 1e3, mesh.p[1] * 1e3, mesh.t.T, lw=0.3, color="k")
ax.set_xlim(0, 15)
ax.set_ylim(0, 15)
ax.set_aspect("equal")
ax.set_title("Mesh (zoomed on bottom-left corner)")
ax.set_xlabel("x [mm]")
ax.set_ylabel("y [mm]")
fig.tight_layout()
fig.savefig("results/02_heatsink_mesh.png", dpi=150)
print("Plots saved to results/02_heatsink_temperature.png and results/02_heatsink_mesh.png")
