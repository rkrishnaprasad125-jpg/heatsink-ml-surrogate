# ANSYS validation screenshots

ANSYS Workbench 2026 R1 (Student), Steady-State Thermal, parametric design points.
Put the screenshots here with these names (the main README links to them):

| File | What it shows |
|---|---|
| `geometry_parameters.png` | DesignModeler model with the parameters (T_base, T_fin, H_fin, N_fins) |
| `mesh.png` | MultiZone hex mesh, 0.5 mm body sizing |
| `named_selections.png` | `Chip` and `Convection` named selections (worksheet rules) |
| `dp0_temperature.png` | Baseline design, T_max = 68.807 °C (Python: 68.816 °C) |
| `design_points_table.png` | Parameter Set table with DP0–DP5 |
| `optimum_temperature.png` | Optimised design, T_max = 80.758 °C (predicted 80.76 °C) |

The ANSYS project itself (`ansys/heatsink.wbpj`, ~40 MB) is not stored in git.
