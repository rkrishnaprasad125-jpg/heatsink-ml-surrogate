"""
airflow.py - how much air a fan pushes through the heat sink, and the
convection coefficient h that results.

WHY THIS FILE EXISTS
--------------------
With a fixed h, "more fins" always looks better. In reality, narrow channels
resist airflow: the fan can only supply limited pressure, so packing more fins
slows the air and lowers h. This file computes h from the geometry and a real
fan, so the optimiser finds a true optimum fin count.

THE MODEL (all standard, published correlations)
-----------------------------------------------
    1. Fan curve (linear approximation of a 60 x 60 mm DC fan):
           dp_fan(Q) = DP_MAX * (1 - Q / Q_MAX)
    2. Heat sink pressure drop, air fully ducted through the fin channels:
           dp_hs(Q) = (K_c + 4 f_app L / D_h + K_e) * rho V^2 / 2
       K_c, K_e : entrance contraction / exit expansion losses (Kays & London)
       f_app    : apparent friction factor, developing laminar flow
                  (Muzychka & Yovanovich)
    3. Operating point: the flow Q where dp_fan(Q) = dp_hs(Q)  (bisection)
    4. Heat transfer coefficient from the channel velocity:
       Teertstra, Yovanovich & Culham (1999) composite model for plate-fin
       heat sinks, valid from fully developed to developing flow.

Everything is vectorised with numpy so millions of designs can be evaluated
in seconds during optimisation.
"""

import numpy as np

from .design import BASE_WIDTH_MM, HEATSINK_LENGTH_MM

# ---- air at ~35 degC -------------------------------------------------------
RHO = 1.145        # density [kg/m^3]
NU = 1.655e-5      # kinematic viscosity [m^2/s]
K_AIR = 0.0268     # thermal conductivity [W/(m K)]
PR = 0.70          # Prandtl number

# ---- fan: typical 60 x 60 x 25 mm DC fan (about 21 CFM, 0.13 inH2O) ---------
Q_MAX = 0.0099     # free-air flow [m^3/s]
DP_MAX = 32.0      # maximum static pressure [Pa]

W = BASE_WIDTH_MM * 1e-3
L = HEATSINK_LENGTH_MM * 1e-3


def _channel_geometry(n_fins, t_fin_mm, h_fin_mm):
    n = np.asarray(n_fins, dtype=float)
    t = np.asarray(t_fin_mm, dtype=float) * 1e-3
    H = np.asarray(h_fin_mm, dtype=float) * 1e-3
    b = (W - n * t) / (n - 1)                  # gap between fins [m]
    n_ch = n - 1                               # channels between fins
    A_flow = n_ch * b * H                      # open flow area [m^2]
    D_h = 2 * b * H / (b + H)                  # hydraulic diameter of one channel
    sigma = n_ch * b / W                       # open-area ratio of the inlet face
    return b, H, n_ch, A_flow, D_h, sigma


def _pressure_drop(Q, b, H, A_flow, D_h, sigma):
    V = Q / A_flow                                         # channel velocity
    Re = np.maximum(V * D_h / NU, 1e-9)
    eps = np.minimum(b, H) / np.maximum(b, H)              # channel aspect ratio
    # Shah & London: fully developed laminar f*Re for a rectangular duct (Fanning)
    fRe_fd = 24 * (1 - 1.3553 * eps + 1.9467 * eps**2 - 1.7012 * eps**3
                   + 0.9564 * eps**4 - 0.2537 * eps**5)
    L_plus = L / (D_h * Re)
    f_app = np.sqrt((3.44 / np.sqrt(L_plus))**2 + fRe_fd**2) / Re
    K_c = 0.42 * (1 - sigma**2)
    K_e = (1 - sigma**2)**2
    return (K_c + 4 * f_app * L / D_h + K_e) * 0.5 * RHO * V**2


def operating_point(n_fins, t_fin_mm, h_fin_mm, iters: int = 60):
    """Flow rate Q [m^3/s] where the fan curve meets the heat sink curve."""
    b, H, n_ch, A_flow, D_h, sigma = _channel_geometry(n_fins, t_fin_mm, h_fin_mm)
    lo = np.zeros_like(b)
    hi = np.full_like(b, Q_MAX)
    for _ in range(iters):                     # bisection on every design at once
        mid = 0.5 * (lo + hi)
        surplus = DP_MAX * (1 - mid / Q_MAX) - _pressure_drop(mid, b, H, A_flow, D_h, sigma)
        lo = np.where(surplus > 0, mid, lo)    # fan still stronger -> more flow
        hi = np.where(surplus > 0, hi, mid)
    return 0.5 * (lo + hi)


def h_from_fan(n_fins, t_fin_mm, h_fin_mm):
    """Convection coefficient h [W/(m^2 K)] for this geometry with the fan.

    Returns (h, Q, V_channel, pressure_drop) as arrays.
    """
    b, H, n_ch, A_flow, D_h, sigma = _channel_geometry(n_fins, t_fin_mm, h_fin_mm)
    Q = operating_point(n_fins, t_fin_mm, h_fin_mm)
    V = Q / A_flow
    # Teertstra et al. (1999): channel Reynolds number based on the gap b
    Re_b_star = (V * b / NU) * (b / L)
    term_fd = (Re_b_star * PR / 2) ** -3                                   # fully developed
    term_dev = (0.664 * np.sqrt(Re_b_star) * PR ** (1 / 3)
                * np.sqrt(1 + 3.65 / np.sqrt(Re_b_star))) ** -3            # developing
    Nu_b = (term_fd + term_dev) ** (-1 / 3)
    h = Nu_b * K_AIR / b
    dp = _pressure_drop(Q, b, H, A_flow, D_h, sigma)
    return h, Q, V, dp
