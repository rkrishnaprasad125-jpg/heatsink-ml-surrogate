"""
design.py - describes ONE heat sink design and the fixed operating conditions.

Picture the heat sink (cross-section, looking along the airflow direction):

        fin   fin   fin   fin          <- fins stick up into the air
        | |   | |   | |   | |
        | |   | |   | |   | |  fin_height
        | |   | |   | |   | |
      +-+-+---+-+---+-+---+-+-+
      |        base           |  base_thickness
      +-------[ CHIP ]--------+
              <-chip->
      <------ BASE_WIDTH ----->

The chip (CPU, power transistor, LED...) sits under the middle of the base and
pushes heat into it. Heat conducts through the aluminium and leaves into the air
from every surface that touches air (convection).

The heat sink also has a LENGTH (into the screen) = HEATSINK_LENGTH. We model only
the 2D cross-section and assume nothing changes along that length.
"""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# FIXED CONSTANTS - the same for every design we simulate.
# (Capital letters is the Python convention for "this is a constant".)
# ---------------------------------------------------------------------------

BASE_WIDTH_MM = 60.0        # overall width of the heat sink [mm]
HEATSINK_LENGTH_MM = 60.0   # length along the airflow, into the screen [mm]
CHIP_WIDTH_MM = 20.0        # width of the chip touching the base [mm]

CHIP_POWER_W = 40.0         # heat produced by the chip [W] (a mid-range CPU / power module)
AMBIENT_TEMP_C = 25.0       # air temperature around the heat sink [deg C]
MAX_CHIP_TEMP_C = 85.0      # typical maximum allowed chip temperature [deg C]

# Material: aluminium alloy 6063 (the most common extruded heat sink alloy)
THERMAL_CONDUCTIVITY = 200.0   # k [W/(m*K)] - how easily heat flows through the metal
DENSITY = 2700.0               # rho [kg/m^3] - used to compute mass

MIN_FIN_GAP_MM = 2.0   # fins closer than this can't be manufactured / air can't flow


@dataclass
class HeatSinkDesign:
    """
    The DESIGN VARIABLES - the things an engineer can change.
    These will later be the INPUTS of our machine learning model.

    @dataclass automatically writes the boring code (__init__, printing, etc.)
    so we can create a design like:
        HeatSinkDesign(n_fins=10, fin_thickness_mm=2, fin_height_mm=30,
                       base_thickness_mm=5, h_conv=25)
    """
    n_fins: int                 # number of fins
    fin_thickness_mm: float     # thickness of each fin [mm]
    fin_height_mm: float        # how far fins stick out above the base [mm]
    base_thickness_mm: float    # thickness of the base plate [mm]
    h_conv: float               # convection coefficient h [W/(m^2*K)]
                                #   ~5-15  : natural convection (no fan)
                                #   ~25-100: forced convection (with a fan)

    def fin_gap_mm(self) -> float:
        """Air gap between neighbouring fins [mm].

        Fins are spread evenly; the first fin is flush with the left edge and the
        last one with the right edge. Total width = fins + gaps:
            BASE_WIDTH = n_fins * t_fin + (n_fins - 1) * gap
        Solving for gap gives the line below.
        """
        return (BASE_WIDTH_MM - self.n_fins * self.fin_thickness_mm) / (self.n_fins - 1)

    def check_valid(self) -> None:
        """Raise an error if the design can't physically exist."""
        if self.n_fins < 2:
            raise ValueError("Need at least 2 fins.")
        if self.fin_gap_mm() < MIN_FIN_GAP_MM:
            raise ValueError(
                f"Fins too crowded: gap = {self.fin_gap_mm():.2f} mm "
                f"(minimum {MIN_FIN_GAP_MM} mm)."
            )
        if min(self.fin_thickness_mm, self.fin_height_mm,
               self.base_thickness_mm, self.h_conv) <= 0:
            raise ValueError("All dimensions and h must be positive.")

    def mass_g(self) -> float:
        """Mass in grams. Simple geometry, no FEA needed:
        cross-section area = base rectangle + n_fins fin rectangles,
        volume = area * length, mass = volume * density."""
        area_mm2 = (BASE_WIDTH_MM * self.base_thickness_mm
                    + self.n_fins * self.fin_thickness_mm * self.fin_height_mm)
        volume_m3 = area_mm2 * HEATSINK_LENGTH_MM * 1e-9   # mm^3 -> m^3
        return volume_m3 * DENSITY * 1000.0                 # kg -> g
