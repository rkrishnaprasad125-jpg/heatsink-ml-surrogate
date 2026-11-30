"""
simulate.py - ONE function that runs the full simulation for one design:

    design  ->  mesh  ->  boundary labels  ->  FEA solve  ->  results (numbers)

This is the function we will later call hundreds of times to build the
machine learning dataset.
"""

import time

from .design import (HeatSinkDesign, HEATSINK_LENGTH_MM, CHIP_WIDTH_MM, CHIP_POWER_W,
                     AMBIENT_TEMP_C, THERMAL_CONDUCTIVITY)
from .geometry import build_mesh, classify_boundary, MM
from .solver import solve_steady_heat


def simulate(d: HeatSinkDesign, return_fields: bool = False) -> dict:
    d.check_valid()
    t_start = time.perf_counter()

    mesh = build_mesh(d)
    chip_facets, convection_facets = classify_boundary(mesh)

    # The chip's power spreads over its contact area (chip width x heat sink length):
    #   q'' [W/m^2] = P / (width * length)
    chip_area_m2 = (CHIP_WIDTH_MM * MM) * (HEATSINK_LENGTH_MM * MM)
    q_flux = CHIP_POWER_W / chip_area_m2

    sol = solve_steady_heat(mesh, k=THERMAL_CONDUCTIVITY, h=d.h_conv,
                            T_inf=AMBIENT_TEMP_C,
                            convection_facets=convection_facets,
                            flux_facets=chip_facets, q_flux=q_flux)
    T = sol["T"]

    T_max = float(T.max())
    # Thermal resistance R = temperature rise / power  [K/W].
    # The problem is LINEAR, so R doesn't depend on the power: double the power,
    # double the rise. That makes R the best single number to describe a heat sink.
    R_th = (T_max - AMBIENT_TEMP_C) / CHIP_POWER_W

    # Energy balance check: heat out by convection must equal chip power.
    Q_out = sol["Q_conv_per_m"] * HEATSINK_LENGTH_MM * MM
    energy_error_pct = 100 * abs(Q_out - CHIP_POWER_W) / CHIP_POWER_W

    results = {
        "T_max_C": T_max,
        "R_th_K_per_W": R_th,
        "mass_g": d.mass_g(),
        "n_nodes": mesh.p.shape[1],
        "energy_balance_error_pct": energy_error_pct,
        "solve_time_s": time.perf_counter() - t_start,
    }
    if return_fields:
        results["mesh"] = mesh
        results["T_field"] = T
    return results
