"""
solver.py - the finite element solution of steady-state heat conduction.

THE PHYSICS (what equation are we solving?)
-------------------------------------------
Steady state (temperatures no longer change with time), no heat made inside the
metal:
        div( k * grad(T) ) = 0          inside the metal (Fourier's law + energy balance)

Boundary conditions (BCs) - what happens at the edges:
    Chip edge  :  -k dT/dn = q''              heat flux IN   (Neumann BC)
    Air edges  :  -k dT/dn = h (T - T_inf)    convection OUT (Robin BC, Newton's law of cooling)
    Insulated  :  -k dT/dn = 0                no flow        (natural BC - nothing to code)
    Fixed temp :   T = T_fixed                (Dirichlet BC - used only in the fin validation)

THE "WEAK FORM" (what the computer actually solves)
---------------------------------------------------
Multiply the equation by a test function v, integrate over the area, and use
integration by parts. The boundary terms bring in the BCs naturally:

    integral over area of   k grad(T) . grad(v)          <- conduction  -> matrix K
  + integral over air edges of  h T v                    <- convection  -> matrix H
  = integral over air edges of  h T_inf v                <- air temp    -> vector
  + integral over chip edge of  q'' v                    <- heat in     -> vector

With T written as sum(T_i * phi_i) over nodes i, this becomes a linear system:
        (K + H) T = f
A is sparse (each node only touches its neighbours), so even 50,000 unknowns
solve in well under a second.

scikit-fem lets us write these integrals almost exactly as above.
"""

import numpy as np
from skfem import (Basis, FacetBasis, ElementTriP1, BilinearForm, LinearForm,
                   Functional, asm, solve, condense)
from skfem.helpers import dot, grad


def solve_steady_heat(mesh, k, h, T_inf, convection_facets,
                      flux_facets=None, q_flux=0.0,
                      fixed_facets=None, T_fixed=None):
    """
    Solve for the temperature field.

    mesh              : scikit-fem triangle mesh (coordinates in metres)
    k                 : thermal conductivity [W/(m K)]
    h                 : convection coefficient [W/(m^2 K)]
    T_inf             : air temperature [deg C]
    convection_facets : boundary edges exposed to air
    flux_facets, q_flux : edges where heat flux q'' [W/m^2] enters (the chip)
    fixed_facets, T_fixed : edges held at a fixed temperature (optional)

    Returns a dict with the nodal temperatures and the total heat removed by
    convection (per metre of depth) for an energy-balance check.
    """
    # ElementTriP1 = linear triangle: temperature varies linearly inside each
    # triangle, defined by the 3 corner (node) values.
    element = ElementTriP1()
    basis = Basis(mesh, element)                      # integrates over triangles (area)
    conv_basis = FacetBasis(mesh, element, facets=convection_facets)  # integrates over edges

    # ---- the integrals of the weak form (u = unknown T, v = test function) ----
    @BilinearForm
    def conduction(u, v, w):
        return k * dot(grad(u), grad(v))

    @BilinearForm
    def convection_lhs(u, v, w):
        return h * u * v

    @LinearForm
    def convection_rhs(v, w):
        return h * T_inf * v

    # ---- assemble: add up every element's contribution into one big system ----
    A = asm(conduction, basis) + asm(convection_lhs, conv_basis)   # matrix
    f = asm(convection_rhs, conv_basis)                             # right-hand side

    if flux_facets is not None and len(flux_facets) > 0:
        flux_basis = FacetBasis(mesh, element, facets=flux_facets)

        @LinearForm
        def heat_in(v, w):
            return q_flux * v

        f = f + asm(heat_in, flux_basis)

    # ---- solve A T = f ----
    if fixed_facets is not None:
        # Dirichlet BC: those nodes are known, so remove them from the system
        # ("condense") and solve only for the unknown ones.
        fixed_dofs = basis.get_dofs(fixed_facets).all()
        T = np.zeros(basis.N)
        T[fixed_dofs] = T_fixed
        T = solve(*condense(A, f, x=T, D=fixed_dofs))
    else:
        T = solve(A, f)

    # ---- post-processing: total heat leaving through the air edges ----
    @Functional
    def convective_loss(w):
        return h * (w["T"] - T_inf)

    Q_conv = asm(convective_loss, conv_basis, T=conv_basis.interpolate(T))

    return {"T": T, "basis": basis, "Q_conv_per_m": Q_conv}
