"""
geometry.py - turns a HeatSinkDesign into a MESH (lots of small triangles).

Why a mesh? The heat equation can't be solved exactly for a complicated shape.
FEA splits the shape into thousands of tiny triangles ("elements"). Inside each
small triangle temperature is assumed to vary in a simple (linear) way. Solving
for the temperature at every triangle corner ("node") gives an approximate
answer that gets more accurate as the triangles get smaller.

Steps in this file:
    1. heatsink_outline()  -> list of corner points of the heat sink shape
    2. mesh_polygon()      -> give the outline to gmsh, which fills it with triangles
    3. classify_boundary() -> label each boundary edge: chip / convection / insulated
"""

import numpy as np
import gmsh
from skfem import MeshTri

from .design import HeatSinkDesign, BASE_WIDTH_MM, CHIP_WIDTH_MM

MM = 1e-3   # multiply a value in mm by this to get metres.
            # FEA is done in SI units (metres, watts, kelvin) so that k and h,
            # which are in W/(m*K) and W/(m^2*K), are consistent.


def heatsink_outline(d: HeatSinkDesign) -> list[tuple[float, float]]:
    """
    Corner points (x, y) in METRES, walking anticlockwise around the shape.
    Origin (0, 0) is the bottom-left corner of the base.

    The two chip-edge points are placed on the bottom edge on purpose, so the
    mesh has nodes exactly where the chip starts and ends.
    """
    W = BASE_WIDTH_MM * MM
    tb = d.base_thickness_mm * MM          # base thickness
    tf = d.fin_thickness_mm * MM           # fin thickness
    top = tb + d.fin_height_mm * MM        # y-coordinate of the fin tips
    gap = d.fin_gap_mm() * MM
    chip_left = (W - CHIP_WIDTH_MM * MM) / 2
    chip_right = (W + CHIP_WIDTH_MM * MM) / 2

    # Bottom edge, left -> right (including the chip corners)
    pts = [(0.0, 0.0), (chip_left, 0.0), (chip_right, 0.0), (W, 0.0)]

    # Now walk back right -> left along the top, going up and down each fin.
    for i in reversed(range(d.n_fins)):
        x0 = i * (tf + gap)    # left face of fin i
        x1 = x0 + tf           # right face of fin i

        if i == d.n_fins - 1:
            pts.append((x1, top))      # last fin: its right face IS the right edge
        else:
            pts.append((x1, tb))       # come along the base top to the fin's right face
            pts.append((x1, top))      # go up the right face of the fin

        if i == 0:
            pts.append((x0, top))      # first fin: its left face IS the left edge,
                                       # the polygon closes back to (0, 0)
        else:
            pts.append((x0, top))      # across the fin tip
            pts.append((x0, tb))       # down the left face of the fin
    return pts


def mesh_polygon(points: list[tuple[float, float]], mesh_size: float) -> MeshTri:
    """
    Use gmsh to fill a polygon with triangles and return it as a scikit-fem mesh.

    mesh_size = target edge length of the triangles [m]. Smaller = more accurate
    but slower. Rule of thumb: at least ~3 elements across the thinnest part.
    """
    gmsh.initialize()                               # start the gmsh engine
    try:
        gmsh.option.setNumber("General.Terminal", 0)   # don't print gmsh logs
        gmsh.model.add("heatsink")

        # 1. Points: gmsh gives every point an integer "tag" (ID).
        point_tags = [gmsh.model.geo.addPoint(x, y, 0.0, mesh_size) for x, y in points]

        # 2. Lines between consecutive points; % n makes the last point join the first.
        n = len(point_tags)
        line_tags = [gmsh.model.geo.addLine(point_tags[i], point_tags[(i + 1) % n])
                     for i in range(n)]

        # 3. A closed loop of lines, then a flat surface inside that loop.
        loop = gmsh.model.geo.addCurveLoop(line_tags)
        gmsh.model.geo.addPlaneSurface([loop])

        # 4. Push the geometry into the model and generate a 2D (triangle) mesh.
        gmsh.model.geo.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
        gmsh.model.mesh.generate(2)

        # 5. Read the mesh back out of gmsh.
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        coords = coords.reshape(-1, 3)[:, :2]          # (x, y, z) -> keep only x, y
        # Element type 2 = 3-node triangle. Returns flat list of node tags.
        _, tri_node_tags = gmsh.model.mesh.getElementsByType(2)
        tri_node_tags = tri_node_tags.reshape(-1, 3)
    finally:
        gmsh.finalize()                             # always shut gmsh down, even on error

    # gmsh node tags are IDs like 1, 2, 7, 42..., not array positions 0, 1, 2...
    # Build a lookup table: tag -> row index in our coordinate array.
    tag_to_index = np.zeros(node_tags.max() + 1, dtype=np.int64)
    tag_to_index[node_tags] = np.arange(len(node_tags))
    triangles = tag_to_index[tri_node_tags]

    # scikit-fem wants points as shape (2, n_nodes) and triangles as (3, n_triangles),
    # hence the .T (transpose). ascontiguousarray lays the numbers out in memory
    # the way scikit-fem prefers (otherwise it prints a warning and copies them).
    return MeshTri(np.ascontiguousarray(coords.T), np.ascontiguousarray(triangles.T))


def classify_boundary(mesh: MeshTri):
    """
    Sort every boundary edge ("facet") into one of three groups:
        chip      : bottom edge under the chip       -> heat flows IN here
        insulated : rest of the bottom edge          -> no heat flow (sits on a PCB)
        convection: every edge touching air          -> heat flows OUT here
    Returns arrays of facet indices for chip and convection (insulated needs
    nothing: in FEA, "do nothing" on an edge automatically means zero heat flow).
    """
    W = BASE_WIDTH_MM * MM
    half_chip = CHIP_WIDTH_MM * MM / 2

    boundary = mesh.boundary_facets()                 # indices of edges on the outline
    # mesh.facets[:, f] = the two node numbers of facet f. Average their
    # coordinates to get each boundary edge's midpoint.
    mid = mesh.p[:, mesh.facets[:, boundary]].mean(axis=1)
    x_mid, y_mid = mid[0], mid[1]

    on_bottom = np.isclose(y_mid, 0.0, atol=1e-9)
    under_chip = on_bottom & (np.abs(x_mid - W / 2) < half_chip)

    chip_facets = boundary[under_chip]
    convection_facets = boundary[~on_bottom]          # ~ means "NOT"
    return chip_facets, convection_facets


def build_mesh(d: HeatSinkDesign, elements_across_fin: int = 3) -> MeshTri:
    """Convenience: design -> mesh, with the mesh size set by the fin thickness."""
    mesh_size = min(d.fin_thickness_mm / elements_across_fin, 1.0) * MM
    return mesh_polygon(heatsink_outline(d), mesh_size)
