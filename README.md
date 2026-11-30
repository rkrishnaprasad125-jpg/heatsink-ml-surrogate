# ML Surrogate for Heat Sink Design

**FEA → machine learning → optimisation, validated against ANSYS at every step.**

A 40 W chip must stay at or below 85 °C. What is the lightest aluminium heat sink that does it?
Answering that with FEA alone means thousands of simulations. Here, a finite element solver
(validated against theory and ANSYS) generates 1,200 designs. A Gaussian process learns them
to **0.11 % error** and runs **~5,000× faster**. That makes it practical to search
**1.14 million designs** in about two minutes, using a real fan model for the airflow.

| | Baseline | **Optimised** |
|---|---|---|
| Fins × thickness × height | 10 × 2 mm × 30 mm | **9 × 1 mm × 13 mm** |
| Base thickness | 5 mm | **3 mm** |
| Mass | 145.8 g | **48.1 g (−67 %)** |
| Chip temperature | 58.0 °C | **85.0 °C (limit)** |
| Check | — | Surrogate 84.98 °C · FEA 84.98 °C · ANSYS 80.758 vs 80.76 °C predicted* |

\*ANSYS uses a fixed ambient temperature, so the comparison excludes the 4.2 °C air-heating term that the optimiser adds.

**Why is the optimum hotter than the baseline?** The goal is *minimum mass*, with 85 °C as a limit, not a
target. The baseline runs at 58 °C, so 27 °C of allowed margin is paid for in extra aluminium. The optimiser
removes material until the limit is just met. The same surrogate can answer the other questions too
(all FEA-checked, same fan):

| Question | Answer | vs baseline |
|---|---|---|
| Lightest design at or below 85 °C | 9 fins, 48.1 g, 85.0 °C | **−67 % mass** |
| Lightest design as cool as the baseline (58 °C) | 13 fins × 1 × 23.5 mm, base 3 mm: 78.7 g, 58.2 °C | **−46 % mass** |
| Coolest design at the baseline's mass (146 g) | 15 fins × 1 × 40 mm, base 5 mm: 145.8 g, 47.2 °C | **−11 °C** |

![Pareto front](results/06_pareto.png)

---

## Validation chain

Every link in the pipeline is checked before the next one relies on it.

| Step | Compared against | Error |
|---|---|---|
| 1. Python FEA solver | Analytical fin equation (textbook) | 0.004 % |
| 2. Python FEA solver | ANSYS Mechanical, 4 random designs | ≤ 0.01 °C (0.01 %) |
| 3. ML surrogate | 200 unseen FEA designs | 0.11 % mean, 0.90 % worst |
| 4. Optimised design | Python FEA and ANSYS | 0.00 °C / 0.002 °C |

<p>
<img src="results/01_fin_validation.png" width="49%" alt="FEA vs analytical fin solution">
<img src="results/02_heatsink_temperature.png" width="49%" alt="Temperature field of the baseline heat sink">
</p>

### ANSYS Mechanical cross-check

A parametric ANSYS Workbench model (DesignModeler parameters, worksheet named selections, MultiZone hex mesh)
was solved at the baseline and at the optimum with the same loads.

<p>
<img src="docs/ansys/dp0_temperature.png" width="49%" alt="ANSYS baseline: 68.807 °C max">
<img src="docs/ansys/optimum_temperature.png" width="49%" alt="ANSYS optimum: 80.758 °C max">
</p>

Left: baseline, 68.807 °C (Python 68.816 °C). Right: optimum, 80.758 °C (predicted 80.76 °C).
More screenshots are in [`docs/ansys/`](docs/ansys/).

## How it works

```
 Design variables          Python FEA (scikit-fem + gmsh)       ML surrogate (GP)          Optimiser
 n_fins, t_fin, H_fin,  →  steady 2D conduction, convection  →  log(R_th) = f(x)       →  1.14 M designs,
 t_base, h                 1,200 Latin Hypercube designs        0.11 % error, 42 µs         + real fan model
                           (validated vs ANSYS)                                             → lightest ≤ 85 °C
```

1. **Physics model.** Steady 2D heat conduction in the extruded profile. Chip heat flux on the base,
   convection on all wetted surfaces. Solved with linear triangular finite elements.
2. **Design of experiments.** Latin Hypercube sampling over 5 variables (fin count 4–15,
   fin thickness 1–3 mm, fin height 10–40 mm, base 3–8 mm, h 10–80 W/m²K), with a minimum 2 mm fin gap.
3. **Surrogate model.** Six models were compared on the same data. The Gaussian process (Matérn kernel,
   one length scale per input) wins because the response is smooth and noise-free.
4. **Real airflow.** The fan curve is matched to the heat sink's pressure drop (Kays & London losses,
   Muzychka–Yovanovich friction). h then comes from the Teertstra (1999) plate-fin correlation, and the
   air's temperature rise is added. More fins means more area but less air, so a true optimum fin count appears.
5. **Optimisation.** An exhaustive grid search on the surrogate, then FEA and ANSYS checks of the winner.

### Surrogate model comparison (200 unseen designs)

| Model | Mean error | Worst error | R² | Prediction time |
|---|---|---|---|---|
| **Gaussian process** | **0.11 %** | **0.90 %** | **1.000** | 42 µs |
| Polynomial (degree 3) | 1.29 % | 7.04 % | 0.999 | 4 µs |
| Neural network (MLP) | 2.81 % | 12.3 % | 0.992 | 4 µs |
| Gradient boosting | 3.26 % | 20.3 % | 0.978 | 64 µs |
| Random forest | 5.11 % | 28.2 % | 0.956 | 226 µs |
| Linear regression | 12.1 % | 42.9 % | 0.851 | 2 µs |

One FEA run takes about 226 ms. The GP is under 1 % error with only 100 training simulations
(see `results/05_learning_curve.png`).

<p>
<img src="results/05_parity_best.png" width="49%" alt="Predicted vs FEA parity plot">
<img src="results/06_min_mass_vs_fins.png" width="49%" alt="Lightest mass for each fin count">
</p>

The real fan model moves the best fin count from **12 (constant h) to 9**. With too few fins most of the
air passes without cooling much; with too many, the narrow channels choke the flow.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python 01_validate_fin.py          # FEA vs analytical fin solution
python 02_simulate_one_heatsink.py # one heat sink, temperature map
python 03_make_design_points.py    # Latin Hypercube table (also used for ANSYS)
python 04_generate_dataset.py      # 1,000 train + 200 test FEA runs (~1.5 min)
python 05_train_surrogate.py       # compare 6 models, save the best
python 06_optimise.py              # optimisation, constant h vs real fan (~2 min)
```

## Repository layout

```
heatsink/            the package
  design.py          design variables, constants, mass, validity checks
  geometry.py        outline + gmsh meshing + boundary classification
  solver.py          finite element solver (scikit-fem)
  simulate.py        design in -> T_max, R_th, mass out
  sampling.py        Latin Hypercube design sampling
  airflow.py         fan curve, pressure drop, h correlation
01_ ... 06_*.py      the pipeline, one script per step
data/                datasets and the ANSYS comparison
models/              trained surrogate (joblib)
results/             all plots and result tables
docs/                learning guide, ANSYS workflow, ANSYS screenshots
```

## Assumptions and limitations

- **2D cross-section.** The extruded profile is the same along its length. Air heating along the flow is
  added as a mean temperature rise, not resolved in the conduction model.
- **Airflow from correlations, not CFD.** The next step is an Icepak or Fluent check of the optimum.
- **No contact resistance or radiation.** Perfect thermal paste is assumed; radiation is small below 100 °C for bare aluminium.
- **The optimum sits on the lower bounds** (1 mm fins, 3 mm base). These are practical extrusion and
  heat-spreading limits. The mass curve is flat between 7 and 12 fins (48–50 g), so the final choice in
  that range can be made on cost or manufacturability.

## Tools

Python · NumPy · SciPy · scikit-fem · gmsh · scikit-learn · pandas · Matplotlib · ANSYS Workbench 2026 R1 (Mechanical, DesignModeler, Parameter Set)

## References

- Incropera et al., *Fundamentals of Heat and Mass Transfer* (fin equation)
- Teertstra, Yovanovich & Culham (1999), *Analytical forced convection modeling of plate fin heat sinks*
- Muzychka & Yovanovich (2004), *Laminar forced convection heat transfer in the combined entry region of non-circular ducts*
- Kays & London, *Compact Heat Exchangers* (entrance and exit loss coefficients)
- Rasmussen & Williams (2006), *Gaussian Processes for Machine Learning*

## License

MIT
