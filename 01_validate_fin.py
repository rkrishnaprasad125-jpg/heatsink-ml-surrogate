"""
01_validate_fin.py - PROVE THE SOLVER IS RIGHT before using it.

Golden rule of simulation: never trust a solver you haven't checked against a
known answer. Here we simulate ONE straight fin and compare with the classic
textbook fin equation (Incropera, "Fundamentals of Heat and Mass Transfer",
straight fin with a convective tip).

Setup (2D, per metre of depth):

    base held at T_b  ->  |=================================|  <- tip also convects
                          <------------- L ----------------->
                          thickness t, air all around (h, T_inf)

Analytical answers (m = sqrt(h * perimeter / (k * area)) = sqrt(2h / (k t))):

    temperature  theta(x)/theta_b = [cosh m(L-x) + (h/mk) sinh m(L-x)]
                                    / [cosh mL + (h/mk) sinh mL]
    heat flow    q_f = sqrt(h * 2 * k * t) * theta_b
                       * [sinh mL + (h/mk) cosh mL] / [cosh mL + (h/mk) sinh mL]

    where theta = T - T_inf (temperature excess above the air).

Run (from the F:\\P1 folder):  .venv\\Scripts\\python.exe 01_validate_fin.py
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                 # draw plots to files, no window needed
import matplotlib.pyplot as plt
from skfem import MeshTri

from heatsink.solver import solve_steady_heat

# ---- inputs (SI units) ----
k = 200.0        # aluminium [W/(m K)]
h = 25.0         # forced air [W/(m^2 K)]
t = 2e-3         # fin thickness 2 mm
L = 30e-3        # fin length 30 mm
T_b = 80.0       # base temperature [deg C]
T_inf = 25.0     # air temperature [deg C]

# ---- mesh: a simple rectangle, no gmsh needed ----
# init_tensor makes a structured grid from the x and y node positions.
# 301 nodes along the fin, 9 across (odd number -> a row of nodes at y = 0).
xs = np.linspace(0.0, L, 301)
ys = np.linspace(-t / 2, t / 2, 9)
mesh = MeshTri.init_tensor(xs, ys)

# ---- label the boundary edges ----
boundary = mesh.boundary_facets()
x_mid = mesh.p[0, mesh.facets[:, boundary]].mean(axis=0)
at_base = np.isclose(x_mid, 0.0)
base_facets = boundary[at_base]          # x = 0 : fixed temperature
convection_facets = boundary[~at_base]   # top, bottom and tip : convection

# ---- solve with FEA ----
sol = solve_steady_heat(mesh, k=k, h=h, T_inf=T_inf,
                        convection_facets=convection_facets,
                        fixed_facets=base_facets, T_fixed=T_b)
T = sol["T"]
q_fea = sol["Q_conv_per_m"]       # heat leaving the fin [W per m of depth]

# ---- analytical solution ----
theta_b = T_b - T_inf
m = np.sqrt(2 * h / (k * t))
r = h / (m * k)                    # the convective-tip ratio h/(mk)
denom = np.cosh(m * L) + r * np.sinh(m * L)
q_exact = np.sqrt(h * 2 * k * t) * theta_b * (np.sinh(m * L) + r * np.cosh(m * L)) / denom

# Temperature along the centre line (nodes with y = 0), sorted by x.
centre = np.isclose(mesh.p[1], 0.0)
order = np.argsort(mesh.p[0, centre])
x_line = mesh.p[0, centre][order]
T_line_fea = T[centre][order]
T_line_exact = T_inf + theta_b * (np.cosh(m * (L - x_line))
                                  + r * np.sinh(m * (L - x_line))) / denom

# ---- compare ----
q_err = 100 * abs(q_fea - q_exact) / q_exact
T_err = np.max(np.abs(T_line_fea - T_line_exact))
biot = h * (t / 2) / k            # Biot number: is the 1D fin assumption OK? (needs << 0.1)

print("=== Fin validation: FEA vs textbook ===")
print(f"Biot number h(t/2)/k      = {biot:.2e}   (<< 0.1, so 1D fin theory is valid)")
print(f"Heat flow  FEA            = {q_fea:.4f} W/m")
print(f"Heat flow  analytical     = {q_exact:.4f} W/m")
print(f"Heat flow  error          = {q_err:.4f} %")
print(f"Tip temp   FEA / exact    = {T_line_fea[-1]:.3f} / {T_line_exact[-1]:.3f} C")
print(f"Max temperature difference along fin = {T_err:.4f} C")
print("RESULT:", "PASS" if q_err < 1.0 and T_err < 0.1 else "FAIL")

# ---- plot ----
Path("results").mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x_line * 1e3, T_line_exact, "k-", lw=2, label="Analytical (fin equation)")
ax.plot(x_line[::15] * 1e3, T_line_fea[::15], "o", color="tab:orange", label="FEA (scikit-fem)")
ax.set_xlabel("Distance from fin base x [mm]")
ax.set_ylabel("Temperature [°C]")
ax.set_title(f"Fin validation: heat flow error {q_err:.3f} %")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("results/01_fin_validation.png", dpi=150)
print("Plot saved to results/01_fin_validation.png")
