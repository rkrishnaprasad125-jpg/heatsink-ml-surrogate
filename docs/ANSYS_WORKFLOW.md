# ANSYS Parametric Workflow — Generating the Training Data

This is the procedure for using **ANSYS Workbench (Student 2026 R1)** to simulate all 200 heat sink designs automatically using **parameters and design points**.

```
03_make_design_points.py  →  data/ansys_paste_table.csv  →  paste into ANSYS Parameter Set
        →  "Update All Design Points" (runs overnight)  →  export results CSV  →  ML (Phase 3)
```

Our Python solver ([heatsink/](../heatsink)) becomes the **independent cross-check**: same designs, different solver. If they agree, you can trust the data.

---

## 0. Key ideas (understand these first)

| Term | Meaning |
|---|---|
| **Parameter** | A value ANSYS is allowed to change (input) or report (output). You make one by ticking the small **P** box next to a value. |
| **Input parameter** | Design variable: fin count, fin thickness, fin height, base thickness, h |
| **Output parameter** | Result: max temperature, mass |
| **Design Point (DP)** | One row of input values = one complete simulation |
| **Parameter Set** | The table of all design points. ANSYS loops through it: change geometry → remesh → solve → record outputs |
| **Named Selection with Worksheet** | A *rule* for picking faces (e.g. "all faces with Y > 0"), instead of clicking them. **Essential**: when the fin count changes, the faces change, and clicked selections break. Rules still work. |

---

## 1. Project setup

1. Open **Workbench 2026 R1** (Start menu → Ansys Student 2026 R1 → Workbench).
2. Save immediately: `F:\P1\ansys\heatsink.wbpj`.
3. Menu **Units** → tick **Display Values as Defined** (each parameter keeps the unit it was created in: mm for geometry, W/m²·°C for h).
4. Toolbox → **Analysis Systems** → drag **Steady-State Thermal** onto the Project Schematic.

## 2. Parametric geometry (DesignModeler)

Right-click **Geometry** → **New DesignModeler Geometry**. Choose **Millimeter** when asked. *(If DesignModeler isn't offered, check Tools → Options → Geometry Import for the geometry editor setting.)*

### 2.1 Base plate
1. Select **XYPlane** → **Sketching** tab → **Rectangle**: draw from the origin.
2. **Dimensions**: horizontal = `60 mm`, vertical = `5 mm`.
3. In Details, tick the **P** box next to the vertical dimension → name it **`T_base`**.
4. **Extrude** this sketch: Depth `60 mm` (this is the heat sink length along the airflow, Z direction). Click **Generate**.

### 2.2 One fin
1. New sketch on **XYPlane**: a rectangle sitting on top of the base at the left edge (x = 0).
2. Dimensions: width → **P** → **`T_fin`** (2 mm); height → **P** → **`H_fin`** (30 mm); vertical distance from the X axis to the fin's bottom edge = 5 mm (call it `V_off`, *no* P box).
3. **Extrude** 60 mm with **Operation = Add Frozen** (keeps the fin as a separate body so it can be patterned). **Generate**.

### 2.3 Pattern the fins
1. **Create → Pattern**, type **Linear**. Geometry = the fin body. Direction = X axis.
2. Set **Offset** = 6.444 mm and **Copies** = 9 for now (the total fin count is copies + 1).
3. **Generate**, then **Create → Boolean → Unite** all bodies into one solid.

### 2.4 Chip footprint (so the heat can be applied to just the chip area)
1. New sketch on **ZXPlane** (the bottom face plane): rectangle from x = 20 to 40 mm spanning z = 0 to 60 mm.
2. **Extrude** with **Operation = Imprint Faces**. This splits the bottom face into left / **chip** / right faces.

### 2.5 Link everything with expressions (Tools → Parameters)
In the **Parameter Manager** → **Parameter/Dimension Assignments**, make the dependent dimensions follow the design parameters:

| Dimension | Expression | Why |
|---|---|---|
| fin sketch `V_off` | `= @T_base` | fins always sit on top of the base |
| Pattern **Offset** | `= (60 - @T_fin) / (@N_fins - 1)` | pitch = gap + t, so the last fin ends flush at x = 60 |
| Pattern **Copies** | `= @N_fins - 1` | total fins = copies + 1 |

In the **Design Parameters** tab, add **`N_fins = 10`** (a parameter with no dimension; it only drives the expressions above).

**Test it:** change `N_fins` to 6 and `T_fin` to 3 → **Generate**. The fins should spread evenly from edge to edge. Set the values back to 10 and 2, then close DesignModeler.

## 3. Mechanical setup (double-click **Model**)

### 3.1 Units and material
- Menu **Units → Metric (m, kg, N, s, V, A)** *before* adding the convection, so h is entered in **W/m²·°C**.
  > ⚠️ In mm units the film coefficient becomes W/mm²·°C, and 25 W/m²K = 2.5e-5 W/mm²·°C. This is the most common ANSYS unit mistake.
- **Geometry → Solid → Material**: Aluminum Alloy. Then set its **isotropic thermal conductivity to 200 W/m·°C** and **density to 2700 kg/m³** in Engineering Data, to match our Python model exactly.

### 3.2 Named Selections (rule-based, so they survive geometry changes)
Right-click **Model → Insert → Named Selection**, set **Scoping Method = Worksheet**:

**`Chip`**
| Action | Entity | Criterion | Operator | Value |
|---|---|---|---|---|
| Add | Face | Location Y | Equal | 0 |
| Filter | Face | Location X | Range | 25 – 35 mm |

(Each face's *location* is its centre. The chip face centre is at x = 30; the two insulated bottom faces are at x = 10 and x = 50.)

**`Convection`**
| Action | Entity | Criterion | Operator | Value |
|---|---|---|---|---|
| Add | Face | Location Y | Greater Than | 0.01 mm |
| Remove | Face | Location Z | Less Than | 0.00001 m |
| Remove | Face | Location Z | Greater Than | 0.05999 m |

> ⚠️ Don't use **Equal** for these. The face centre may be stored as 0.0600000001, so an exact match silently fails and one end face stays in. That made ANSYS 0.9 °C too cool in our first run (41 faces, 4.11e-2 m²). Expected: **39 faces, 4.02e-2 m²**.

The two Remove rows exclude the front and back end faces. This matches the 2D assumption (no change along the length), so ANSYS and Python solve **the same problem**. Write that down as a modelling assumption.

Click **Generate** and check visually: Chip = the middle strip on the bottom, Convection = every face exposed to air. In the details, set **Generate on Refresh = Yes**.

### 3.3 Mesh (stay under the student limit of ~128k nodes)
- **Mesh → Element Order = Linear** (same as our Python P1 elements, and fewer nodes).
- **Insert → Method → MultiZone** on the body: Src/Trg Selection = Automatic, Sweep Size Behavior = Sweep Element Size, **Sweep Element Size = 0.01 m** (6 layers along Z; temperature doesn't change along Z, so few layers are needed).
  > A plain **Sweep** failed ("non-sweepable body" / "source and target faces are adjacent"), because the chip imprint cuts a small strip into the end faces. MultiZone finds its own source faces, so no face has to be picked by hand, which is also safer for design points.
- **Insert → Sizing** on the body: **Element Size = 0.5 mm** (gives 2+ elements across the thinnest 1 mm fin).
- Generate and check the node count in Mesh → Statistics. The worst case (15 thin, tall fins) should still be well under the limit.

### 3.4 Loads
- **Heat Flow** on Named Selection `Chip`: **40 W**.
- **Convection** on Named Selection `Convection`: Film Coefficient **25 W/m²·°C** → tick **P** → this becomes `h_conv`. Ambient **25 °C**.
- Faces with no load are insulated automatically (same as in Python).

### 3.5 Results (outputs)
- **Solution → Insert → Thermal → Temperature**. In Details → Results → **Maximum** → tick **P** → `T_max`.
- **Geometry → Solid → Properties → Mass** → tick **P** → `Mass`.
- *(Energy balance)* **Solution → Insert → Probe → Reaction**, Boundary Condition = Convection → **P** → `Q_conv`. It should read about −40 W.

**Solve.** Expected DP0 result: **T_max ≈ 68.8 °C**, mass ≈ 146 g. If it's very different, check units first.

## 4. Before the big run: validation and mesh check

| Check | How | Pass if |
|---|---|---|
| ANSYS vs Python, DP0 | Compare T_max with `02_simulate_one_heatsink.py` (68.80 °C) | Within ~1% |
| Mesh convergence | Re-solve DP0 at element size 1.0 / 0.5 / 0.25 mm | T_max changes < 0.5% between the two finest |
| Energy balance | `Q_conv` probe | ≈ −40 W |

Take screenshots of the temperature contour, the mesh and the named selections. These are your presentation slides.

## 5. Running all 200 design points

1. Back in Workbench, double-click **Parameter Set**.
2. Check the **input columns order** in the **Table of Design Points** (e.g. P1 T_base, P2 T_fin, P3 H_fin, P4 N_fins, P5 h_conv; yours may differ).
3. Open `F:\P1\data\ansys_paste_table.csv` in Excel and **reorder its columns to match ANSYS**. Check the units match (mm, W/m²·°C).
4. Row 1 of the file is DP0 (the baseline), which you already have. Copy **rows 2–201** (values only, no header), click the empty first input cell of the next row in ANSYS, and press **Ctrl+V**.
5. **First test 5 design points only**: select DP1–DP5 → right-click → **Update Selected Design Points**. Check the results look sensible, and note how long one takes.
6. Then **Update All Design Points**. Leave it running (expect roughly 30–90 s per DP, so a few hours; overnight is fine). **Save the project first.**
7. When it finishes: right-click the table → **Export Table Data as CSV** → save as `F:\P1\data\ansys_results.csv`.
8. Failed DPs (red) are normal occasionally (a geometry or mesh hiccup). Try **Update Selected** again, otherwise exclude them and note how many failed.

## 6. What happens next (Phase 3)
- `04_python_fea_same_points.py`: run our Python solver on the same 201 designs → a **Python vs ANSYS parity plot**.
- `05_train_surrogate.py`: train ML models on `ansys_results.csv`.
- Optional extra: run the same DOE through **optiSLang** (it's installed) and compare its built-in surrogate (MOP) with your own models.

## Troubleshooting
| Problem | Fix |
|---|---|
| Fins don't move when N_fins changes | The pattern expressions aren't assigned; check the Parameter Manager |
| Convection missing on some fins after update | You clicked faces instead of using Worksheet rules, or Generate on Refresh = No |
| T_max is 1000× wrong | Unit mix-up for h (W/m² vs W/mm²) |
| "Exceeds problem size limits" | Increase element size to 0.6 mm or reduce sweep divisions to 4 |
| Design point fails | Geometry invalid (fins overlap); check that the gap is ≥ 2 mm in `design_points_full.csv` |
