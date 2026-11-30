"""
sampling.py - Latin Hypercube Sampling of heat sink designs.

Used by 04_generate_dataset.py. (03_make_design_points.py does the same thing
inline for the ANSYS table; this is the reusable version.)
"""

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .design import HeatSinkDesign

# name : (low, high)  - same ranges as the ANSYS design points
RANGES = {
    "n_fins":            (4,    15),
    "fin_thickness_mm":  (1.0,  3.0),
    "fin_height_mm":     (10.0, 40.0),
    "base_thickness_mm": (3.0,  8.0),
    "h_conv":            (10.0, 80.0),
}
INPUTS = list(RANGES.keys())


def _is_valid(row) -> bool:
    d = HeatSinkDesign(int(row.n_fins), row.fin_thickness_mm, row.fin_height_mm,
                       row.base_thickness_mm, row.h_conv)
    try:
        d.check_valid()
        return True
    except ValueError:
        return False


def lhs_designs(n_valid: int, seed: int) -> pd.DataFrame:
    """Return n_valid feasible designs from one Latin Hypercube.

    About 6 % of samples are infeasible (fins too crowded), so we ask for 10 %
    extra and keep the first n_valid feasible ones. If that is not enough
    (unlucky seed), we ask again with more extra.
    """
    extra = 1.10
    while True:
        sampler = qmc.LatinHypercube(d=len(RANGES), seed=seed, optimization="random-cd")
        u = sampler.random(n=int(np.ceil(extra * n_valid)))
        lows = [r[0] for r in RANGES.values()]
        highs = [r[1] for r in RANGES.values()]
        df = pd.DataFrame(qmc.scale(u, lows, highs), columns=INPUTS)
        # Integer fin count: sample 3.5..15.5 then round, so 4..15 get equal shares.
        df["n_fins"] = np.round(3.5 + u[:, 0] * 12).astype(int).clip(4, 15)
        for col in ["fin_thickness_mm", "fin_height_mm", "base_thickness_mm"]:
            df[col] = df[col].round(2)
        df["h_conv"] = df["h_conv"].round(1)
        df = df[df.apply(_is_valid, axis=1)]
        if len(df) >= n_valid:
            return df.head(n_valid).reset_index(drop=True)
        extra += 0.10
