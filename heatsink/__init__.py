"""
The `heatsink` package: everything needed to simulate one heat sink.

A "package" in Python is just a folder that contains an __init__.py file.
Because this file exists, other scripts can write:

    from heatsink.design import HeatSinkDesign

Modules inside this package:
    design.py    -> WHAT we are simulating (dimensions, material, fixed constants)
    geometry.py  -> the SHAPE: draws the outline and cuts it into triangles (mesh)
    solver.py    -> the PHYSICS: finite element solution of the heat equation
    simulate.py  -> glues the three together: design in -> results out
"""
