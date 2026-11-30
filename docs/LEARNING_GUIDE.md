# Learning Guide — ML Surrogate for Heat Sink Design

This guide explains **everything** in the project: the engineering problem, the physics, how FEA works, what every file does, and the questions an interviewer is likely to ask. Read it alongside the code. Every code file also has detailed comments.

---

## Part 1 — The big picture

### The real-world problem
Every power electronic device turns part of its power into heat: CPUs, GPUs, EV inverters (IGBTs/MOSFETs), LED drivers, phone chargers. If the chip goes above about **85–125 °C**, it slows down, ages faster, or fails. A **heat sink** is a piece of aluminium with fins that spreads the heat and hands it to the air.

The engineer's job is to pick the fin count, fin thickness, fin height, base thickness and fan speed so that:
- the chip stays **below its temperature limit**, and
- the heat sink is as **light, small and cheap** as possible.

### Why the "ML surrogate" idea
- One accurate thermal simulation takes seconds to hours (here about 0.2 s in 2D; a full 3D CFD run in ANSYS Icepak takes minutes to hours).
- Optimisation needs to test **thousands to millions** of designs, which is too slow with simulation alone.
- So we run a **few hundred** simulations, train an ML model on the results, and the model then predicts a new design in **about a microsecond**. We use it to search for the best design, then **verify the winner with one real simulation**.

The ML model doesn't know physics. It **learns the input → output pattern** from our simulations and **interpolates** between them. It's only trustworthy **inside the range it was trained on**.

### Project roadmap
| Phase | Script | What it does | Status |
|---|---|---|---|
| 1 | `01_validate_fin.py` | Prove the solver matches textbook theory | ✅ Done |
| 1 | `02_simulate_one_heatsink.py` | Simulate one realistic heat sink | ✅ Done |
| 2 | `03_make_design_points.py` | 200 designs by Latin Hypercube → table for ANSYS | ✅ Done |
| 2 | ANSYS Workbench Design Points | ANSYS validation: 4 designs agree with Python within 0.01 °C (`data/ansys_validation.csv`) | ✅ Done |
| 2 | `04_generate_dataset.py` | 1000 training + 200 test designs with the validated Python solver (81 s) | ✅ Done |
| 3 | `05_train_surrogate.py` | Train and compare 6 ML models, learning curve, check vs ANSYS | ✅ Done |
| 4 | `heatsink/airflow.py` + `06_optimise.py` | Real fan model for h; lightest heat sink below 85 °C, verified with FEA | ✅ Done |
| 5 | `app.py` | Streamlit demo with sliders | Later |

---

## Part 2 — The physics (heat transfer)

### Three ways heat moves
1. **Conduction**: through solid metal. **Fourier's law:** `q'' = -k · dT/dx`
   - `q''` = heat flux [W/m²] (heat per unit area)
   - `k` = thermal conductivity [W/(m·K)]. Aluminium ≈ 200, copper ≈ 400, steel ≈ 50, plastic ≈ 0.2
   - The minus sign means heat flows from hot to cold.
2. **Convection**: from a surface into moving air. **Newton's law of cooling:** `q'' = h · (T_surface − T_air)`
   - `h` = convection coefficient [W/(m²·K)]. It's not a material property: it depends on the airflow.
   - Natural convection (no fan): 5–15. Fan cooling: 25–100+. Liquid cooling: 500–10,000.
3. **Radiation**: we ignore it here. It's small for a bare aluminium heat sink at about 70 °C, and saying so is a fair modelling assumption.

### Why fins work
Heat lost = `h · A · ΔT`. You can't easily raise `h` (that needs a bigger fan) or `ΔT` (the chip limit is fixed), so you **increase the area A** by adding fins.

But a fin isn't perfectly effective: its tip is cooler than its base, because heat has to conduct up the fin. **Fin efficiency** η = (actual heat removed) / (heat removed if the whole fin were at base temperature). Thin, long fins have low efficiency.

### The fin equation (used in validation)
For a thin straight fin: `m = sqrt(h · Perimeter / (k · Area))`. In 2D per unit depth, `m = sqrt(2h / (k·t))`.
The parameter `mL` tells you how effective the fin is:
- `mL` small (< 1): fin is nearly all at base temperature, so efficiency is high.
- `mL` large (> 2): adding more length adds almost nothing.

### Thermal resistance — the key number
`R_th = (T_max − T_ambient) / P` [K/W], like electrical resistance (ΔV = I·R ↔ ΔT = P·R).
- Our problem is **linear** (k and h are constant), so **R_th doesn't depend on power**. Double P and you double ΔT. That's why we'll train the ML model to predict **R_th** rather than temperature at one specific power.
- Heat sink datasheets quote R_th in exactly these units.
- Example: our design has R_th = 1.09 K/W, so at 40 W ΔT = 43.8 K, and T = 25 + 43.8 = 68.8 °C ✅.

### Biot number
`Bi = h · (t/2) / k` compares resistance inside the solid with resistance at the surface. If Bi << 0.1, temperature is almost uniform across the fin thickness, so 1D fin theory is valid. Ours is 1.25×10⁻⁴.

---

## Part 3 — How FEA works (finite element analysis)

### The governing equation
Steady state (temperature no longer changing) with no heat generated inside the metal:

```
∇ · (k ∇T) = 0
```
This says: at every point, heat in = heat out.

### Boundary conditions (BCs): what happens at the edges
| Type | Meaning | Where we use it |
|---|---|---|
| **Dirichlet** | Temperature is fixed: `T = T₀` | Fin base in the validation |
| **Neumann** | Heat flux is fixed: `−k ∂T/∂n = q''` | Chip edge (heat in); insulated bottom (q'' = 0) |
| **Robin** (convection) | Flux depends on temperature: `−k ∂T/∂n = h(T − T∞)` | Every surface touching air |

An insulated edge needs **no code**: a zero-flux Neumann condition is the "natural" default in FEA.

### The steps of FEA
1. **Mesh**: split the shape into small triangles ("elements"). Their corners are "nodes".
2. **Shape functions**: inside each triangle, assume T varies linearly between its 3 nodes. That's `ElementTriP1` ("P1" = polynomial of degree 1). The unknowns are just the temperatures at the nodes.
3. **Weak form**: multiply the equation by a "test function" v, integrate over the area, and integrate by parts. This lowers the derivative order and brings the boundary conditions in naturally:
   ```
   ∫ k ∇T·∇v dA  +  ∫_air h T v ds   =   ∫_air h T∞ v ds  +  ∫_chip q'' v ds
      conduction       convection          air temperature      heat input
   ```
4. **Assembly**: compute each triangle's small contribution and add them into one big matrix. The result is a linear system `A · T = f`. In structural FEA this is the famous `K · u = F` (stiffness matrix × displacement = force). Thermal FEA works the same way: A is the "conductance matrix".
5. **Solve**: A is **sparse** (each node only connects to its neighbours), so even 100,000 unknowns solve quickly.
6. **Post-process**: compute T_max, R_th, heat balance, and make plots.

### How do I know the answer is right? (Verification)
1. **Compare with an analytical solution**: `01_validate_fin.py` gives 0.004% error vs the textbook.
2. **Energy balance**: heat out by convection must equal the chip power. We get 0.0000% error.
3. **Mesh convergence**: refine the mesh until the answer stops changing (Phase 2).
4. **Sanity check by hand**: surface area ≈ 0.040 m², so R ≈ 1/(h·A·η) = 1/(25 × 0.040 × 0.97) ≈ 1.03 K/W. FEA gives 1.09 K/W. They're close, and FEA is a bit higher because it also includes spreading resistance in the base, which the hand calculation ignores.

---

## Part 4 — Modelling assumptions (be ready to defend these)

| Assumption | Why it's acceptable | Limitation / future improvement |
|---|---|---|
| **2D cross-section** | Extruded heat sinks have the same profile along their length | Ignores air heating up along the length and a chip shorter than the heat sink |
| **Constant h on all surfaces** | Standard first-level design approach | In reality h depends on fin spacing and air speed. Narrow gaps choke airflow. Next step: an h correlation or CFD. |
| **Constant k** | Aluminium's k barely changes from 25 to 100 °C | — |
| **No radiation** | Small for bare aluminium at < 100 °C | Black anodising increases radiation |
| **No contact resistance** | Assumes perfect thermal paste | Real thermal interface material adds about 0.1–0.5 K/W |
| **Chip heat as uniform flux** | Simple and common | Real chips have hot spots |

**Interview tip:** stating limitations clearly makes you look more competent, not less.

---

## Part 5 — The software tools

| Tool | What it is | Industry equivalent |
|---|---|---|
| **Python 3.12** | Programming language | — |
| **venv** (`.venv` folder) | An isolated set of libraries just for this project, so other projects don't conflict | — |
| **NumPy** | Fast arrays and maths | MATLAB |
| **gmsh** | Builds geometry and meshes it | ANSYS Meshing, HyperMesh |
| **scikit-fem** | Finite element library: you write the weak form, it assembles and solves | The solver inside ANSYS / Abaqus |
| **Matplotlib** | Plots | — |
| **pandas** | Data tables (CSV) | Excel |
| **scikit-learn** | Machine learning models | — |

**Why not ANSYS?** ANSYS is a black box: you click buttons. Here you write the physics yourself, which proves you understand FEA, and it's free and fully automatable, which matters when you're running 500 simulations.

### How to run things
Open PowerShell in `F:\P1` and run:
```powershell
.venv\Scripts\python.exe 01_validate_fin.py
```
```powershell
.venv\Scripts\python.exe 02_simulate_one_heatsink.py
```
Plots go into the `results\` folder.

---

## Part 6 — File-by-file walkthrough

```
F:\P1\
├── requirements.txt            list of libraries
├── heatsink\                   the reusable "engine" (a Python package)
│   ├── __init__.py             marks the folder as a package
│   ├── design.py               design variables + fixed constants
│   ├── geometry.py             outline → mesh → boundary labels
│   ├── solver.py               FEA (weak form, assemble, solve)
│   └── simulate.py             one function: design → results
├── 01_validate_fin.py          proves the solver is correct
├── 02_simulate_one_heatsink.py runs one design, makes plots
├── results\                    output images and data
└── docs\LEARNING_GUIDE.md      this file
```

**Why split into files?** Each file has one job. When we generate 500 designs later, the data-generation script just calls `simulate(design)` 500 times without repeating any FEA code. This is called **separation of concerns**.

### `heatsink/design.py`
- **Constants** (capital letters): things that never change, such as base width 60 mm, chip power 40 W, aluminium properties.
- **`@dataclass HeatSinkDesign`**: a container for the 5 **design variables** (these become the ML inputs):
  `n_fins`, `fin_thickness_mm`, `fin_height_mm`, `base_thickness_mm`, `h_conv`.
- **`fin_gap_mm()`**: from `W = n·t + (n−1)·gap`, so `gap = (W − n·t)/(n−1)`.
- **`check_valid()`**: rejects impossible designs (fins overlapping or gaps under 2 mm).
- **`mass_g()`**: area × length × density. No FEA needed because it's simple geometry.

### `heatsink/geometry.py`
- **`MM = 1e-3`**: converts mm to metres. FEA must use SI units so `k` and `h` (which contain metres) are consistent. **Unit mistakes are the most common FEA error.**
- **`heatsink_outline()`**: walks around the shape anticlockwise, listing corners. The bottom edge includes the two chip corners so the mesh has nodes exactly where the chip begins and ends. Then it goes right → left along the top, stepping up and down every fin.
- **`mesh_polygon()`** gives the outline to gmsh:
  1. `addPoint` for each corner (the last argument is the target element size)
  2. `addLine` between consecutive points (`% n` wraps the last point back to the first)
  3. `addCurveLoop` + `addPlaneSurface` makes the area inside the loop
  4. `synchronize` + `generate(2)` builds a 2D triangle mesh
  5. `getNodes` / `getElementsByType(2)` read the result (type 2 = 3-node triangle)
  6. gmsh numbers nodes with "tags" (IDs) that aren't 0, 1, 2…, so we build a `tag_to_index` lookup table.
  7. `try/finally` ensures `gmsh.finalize()` always runs, even if something fails.
- **`classify_boundary()`**: finds the midpoint of every boundary edge. If the midpoint is at y = 0 and under the chip, it's a chip edge. If it's at y = 0 elsewhere, it's insulated. Everything else is convection.
- **`build_mesh()`**: mesh size = fin thickness / 3, giving at least about 3 elements across the thinnest feature.

### `heatsink/solver.py`
- `ElementTriP1()`: linear triangle element.
- `Basis(mesh, element)`: knows how to integrate over **triangle areas**.
- `FacetBasis(..., facets=...)`: knows how to integrate over **chosen boundary edges**.
- `@BilinearForm`: a term that contains **both** the unknown `u` and the test function `v`. It becomes the **matrix**.
- `@LinearForm`: a term with **only** `v`. It becomes the **right-hand-side vector**.
- `asm(...)`: **assemble**, which loops over all elements and builds the global matrix or vector.
- `condense(...)`: removes the nodes with fixed temperature (Dirichlet) from the system.
- `solve(A, f)`: sparse linear solve.
- `@Functional` `convective_loss`: integrates `h(T − T∞)` over the air edges to get the heat leaving, used for the energy-balance check.

### `heatsink/simulate.py`
- `q_flux = P / (chip width × length)`: converts 40 W into W/m² on the chip contact area.
- Calls mesh → classify → solve, then computes `T_max`, `R_th`, mass and the energy-balance error.
- Returns a **dictionary** of numbers. Each dictionary will become one row of the ML dataset.

### `01_validate_fin.py`
- Uses a simple rectangular mesh (`MeshTri.init_tensor`) of one fin.
- The base is held at 80 °C, and all other edges convect.
- Compares the FEA heat flow and the temperature along the centreline with the textbook formula.
- **Result:** heat-flow error 0.004%, max temperature difference 0.001 °C. **PASS.**

### `02_simulate_one_heatsink.py`
- 10 fins × 2 mm × 30 mm, 5 mm base, h = 25 (fan cooled), 40 W chip.
- **Result:** T_max = 68.8 °C (safe), R_th = 1.09 K/W, mass = 146 g, energy error ≈ 0%, time 0.2 s.
- Plots: the temperature map (hottest above the chip, outer fins coolest) and the mesh.

---

## Part 7 — Interview questions and answers

**Q: What is a surrogate model?**
A fast approximation of a slow simulation, trained on simulation data. It lets you run optimisation or real-time what-if studies that would be too slow with the solver directly.

**Q: Why not just use the FEA directly for optimisation?**
Optimisers such as genetic algorithms need tens of thousands of evaluations. Even at 0.2 s each that's hours, and with 3D CFD at 10 minutes each it's months. The surrogate takes microseconds.

**Q: How did you verify your FEA?**
Three ways: against the analytical fin solution (0.004% error), an energy balance (heat in = heat out), and a mesh convergence study.

**Q: What boundary conditions did you use?**
A heat flux at the chip (Neumann), convection on air-exposed surfaces (Robin), and insulated elsewhere on the bottom (zero-flux Neumann, the natural BC).

**Q: Why predict thermal resistance instead of temperature?**
Because the problem is linear, R_th is independent of power. One model then works for any chip power: `T = T_amb + P·R_th`.

**Q: Why 2D?**
Extruded heat sinks have a constant cross-section, and 2D is fast enough to generate hundreds of samples. The trade-off is that it ignores the air heating up along the length.

**Q: What is the weak form and why use it?**
It's an integral form of the PDE, obtained by multiplying by a test function and integrating by parts. It needs only first derivatives, which suits piecewise-linear elements, and Neumann and Robin conditions appear naturally as boundary integrals.

**Q: What is mesh convergence?**
Refining the mesh until the output changes by less than a tolerance (say 0.5%). Using a coarser mesh than that is inaccurate, and using a finer one wastes time.

**Q: What's the biggest limitation of your model?**
Constant h. In reality, narrow fin gaps restrict airflow and reduce h, so there's an optimal fin count. A constant h will push the optimiser towards "as many fins as possible". The improvement is to make h depend on fin spacing using a correlation (for example Teertstra's for plate-fin heat sinks).

**Q: What's the Biot number?**
The ratio of internal conduction resistance to surface convection resistance. If Bi << 0.1, the temperature is uniform across the thickness, which justifies 1D fin theory.

---

## Part 8 — Data and machine learning (Phase 2–3)

### Where the data came from
- **ANSYS Mechanical** (parametric DesignModeler model, 3D) was run on 4 designs. All 4 agree with the Python solver to within **0.01 °C**, and the mass matches exactly.
- Because the Python solver is validated, it generates the bulk data: **1000 training designs + 200 separate test designs**, each from its own Latin Hypercube, in **81 seconds** on 4 CPU cores (`04_generate_dataset.py`).

### The ML setup (`05_train_surrogate.py`)
| Idea | What we did | Why |
|---|---|---|
| **Inputs (features)** | n_fins, fin thickness, fin height, base thickness, h | The 5 design variables |
| **Target** | log(R_th) | R_th spans 0.27–7.4 K/W. Log makes the error relative (%). |
| **Train / test split** | Train on 1000, score on 200 never seen | A model must be judged on new designs, not memorised ones |
| **Scaling** | StandardScaler inside each pipeline | Fin count (~10) and h (~50) must be on similar scales for GP and neural nets |
| **Pipeline** | `make_pipeline(scaler, model)` | Scaling is learned from training data only, so there's no leak from the test set |

### Results (200 unseen designs)
| Model | Mean error | Max error | Temperature error at 40 W |
|---|---|---|---|
| **Gaussian process** | **0.11 %** | **0.90 %** | **0.06 °C** |
| Polynomial (degree 3) | 1.29 % | 7.0 % | 0.82 °C |
| Neural network (MLP) | 2.81 % | 12.4 % | 1.75 °C |
| Gradient boosting | 3.26 % | 20.3 % | 2.18 °C |
| Random forest | 5.11 % | 28.3 % | 3.21 °C |
| Linear regression | 12.10 % | 42.9 % | 7.43 °C |

- **Speed:** FEA ≈ 226 ms per design; Gaussian process ≈ 46 µs, so **≈ 4,900× faster**.
- **Against ANSYS directly:** the surrogate is within **0.04–0.21 %** of the ANSYS temperature rise on all 4 validated designs.
- **Learning curve:** the Gaussian process is already below **1 % error with 100 simulations**, and 0.4 % with 200. The neural network needs far more data.

### Why the Gaussian process wins here
- The FEA output is a **smooth, noise-free** function of 5 inputs. That's exactly what a GP is built for: it interpolates between known points using a smooth kernel (Matérn), and learns how sensitive the output is to each input (one length-scale per input).
- Tree models (random forest, boosting) predict in **steps**, so they're poor at smooth physics.
- Neural networks are very flexible but **data-hungry**; with a few hundred points they underfit.
- A GP also gives an **uncertainty** with every prediction, which is useful for active learning later.
- **Weakness:** training cost grows with n³, so GPs get slow beyond about 10,000 points. Not a problem here.

### Plots
- `results/05_model_comparison.png`: accuracy of all 6 models
- `results/05_parity_best.png`: predicted vs FEA for the best model
- `results/05_learning_curve.png`: error vs number of simulations

---

## Part 9 — Optimisation and the real fan (Phase 4)

### The question
*What is the lightest heat sink that keeps a 40 W chip at or below 85 °C?*
Minimise mass over (fins, fin thickness, fin height, base thickness), subject to T_max ≤ 85 °C and a fin gap of at least 2 mm.

### Why constant h was not enough
With a fixed h, extra fins always add area for free. In reality a fan has limited pressure. Narrow channels resist flow, so packing more fins gives **less air**. `heatsink/airflow.py` models this:
1. **Fan curve** (60 mm fan, linear): Δp = 32 Pa × (1 − Q / 0.0099 m³/s)
2. **Heat sink pressure drop**: entrance and exit losses (Kays & London) plus developing laminar friction (Muzychka & Yovanovich, Shah & London f·Re)
3. **Operating point**: the Q where the two curves cross, found by bisection
4. **h** from the channel velocity: Teertstra, Yovanovich & Culham (1999) plate-fin correlation
5. **Air heating**: air leaving the fins is hotter. We add the mean rise P / (2 ρ c_p Q) to T_max

The surrogate already takes h as an input, so **no retraining was needed**. The physics model gives h, and the ML model gives the conduction answer. That separation is a good design point to mention.

### How the search works (`06_optimise.py`)
A brute-force grid of **1.14 million designs** (12 fin counts × 41 thicknesses × 61 heights × 41 bases), for each of two scenarios. With the surrogate this takes about 2 minutes. With FEA (0.23 s each) it would take about 3 days. The winner is then checked with a real FEA run.

### Results
| Design | Fins | t_fin | H_fin | t_base | h | Mass | T_max (FEA) |
|---|---|---|---|---|---|---|---|
| Baseline | 10 | 2.0 | 30.0 | 5.0 | 38.7 | 145.8 g | 58.0 °C |
| Optimum, constant h = 38 | 12 | 1.0 | 10.5 | 3.0 | 38.0 | 49.6 g | 84.6 °C |
| **Optimum, real fan** | **9** | **1.0** | **13.0** | **3.0** | **43.7** | **48.1 g** | **85.0 °C** |

- **67 % lighter than the baseline** (146 g → 48 g). The baseline was over-designed: it runs at 58 °C when 85 °C is allowed.
- Surrogate vs FEA at the optimum: **84.98 vs 84.98 °C**.
- Fan model at the optimum: 8.7 CFM, Δp 18.7 Pa, h 43.7 W/m²K, air rise 8.4 °C, gap 6.4 mm.
- **The fan moves the optimum from 12 to 9 fins.** With 4 fins the gaps are wide and the air passes without cooling well (99 g needed). With 13+ fins the channels choke the flow.

### Be honest about these (interviewers like it)
- **The curve is flat between 7 and 12 fins** (48–50 g). In practice you would pick from that range by cost or manufacturability.
- **The optimum sits on the bounds**: fin thickness 1 mm and base 3 mm are the minimum allowed. A thinner design would be lighter, but extrusion limits and spreading under the chip make these sensible floors.
- The fan model uses textbook correlations, not CFD. Next step: an Icepak or Fluent check of the optimum.
- The air heating is added after the surrogate, as a mean temperature rise. That is a first-order correction.

### Plots
- `results/06_min_mass_vs_fins.png`: lightest feasible mass for each fin count, constant h vs real fan
- `results/06_pareto.png`: mass vs temperature for all designs, with the Pareto front, the optimum and the baseline

### Interview Q&A
- **Why brute force and not a genetic algorithm?** The surrogate is so cheap that evaluating a million points takes minutes, and it guarantees the global optimum on the grid. A GA or Bayesian optimisation becomes necessary when each evaluation is expensive or there are many variables.
- **What is a Pareto front?** The set of designs where you cannot reduce mass without raising temperature. Every other design is beaten on both.
- **How do you know the optimum is real?** It was re-run with FEA (agreement within 0.01 °C) and can be checked in ANSYS with the same inputs.

---

## Glossary
- **Node**: a corner point of the mesh where temperature is computed.
- **Element**: one small triangle of the mesh.
- **DOF (degree of freedom)**: one unknown in the system. Here, one temperature per node.
- **Facet**: an edge of an element (in 2D). Boundary facets lie on the outline.
- **Sparse matrix**: a matrix that is mostly zeros, stored efficiently.
- **Design variable / feature**: an input the engineer controls (and an ML input).
- **Target / label**: the output the ML model predicts (R_th, T_max).
- **Interpolation vs extrapolation**: predicting inside vs outside the training range. ML is only reliable for interpolation.
