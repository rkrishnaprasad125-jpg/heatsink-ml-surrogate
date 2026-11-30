"""
05_train_surrogate.py - train and compare machine learning surrogate models.

GOAL
----
Learn   R_th = f(n_fins, fin_thickness, fin_height, base_thickness, h)
from the FEA dataset, so a new design can be evaluated in microseconds.

We predict thermal resistance R_th, not temperature: the problem is linear, so
T_max = T_ambient + P * R_th works for ANY chip power with one model.

WHAT THIS SCRIPT DOES
---------------------
1. Loads 1000 training designs and 200 separate test designs (data/).
2. Trains 6 models of increasing flexibility on the same data.
3. Scores each on the 200 test designs it has never seen.
4. Learning curve: how many simulations does each model need?
5. Checks the best model directly against the 4 ANSYS results.
6. Saves the best model to models/surrogate.joblib for the optimiser.

KEY ML IDEAS (see the Learn tab / LEARNING_GUIDE.md)
  * Train/test split  - judge a model only on data it didn't train on.
  * Feature scaling   - put inputs on similar scales (fins ~10, h ~50) so
                        distance-based models (GP, neural net) treat them fairly.
  * Log target        - R_th spans 0.27 to 7.4 K/W (27x). Learning log(R_th)
                        makes errors relative (%), which is what engineers care about.

Run (from F:\\P1):  .venv\\Scripts\\python.exe 05_train_surrogate.py
"""

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.exceptions import ConvergenceWarning

from heatsink.sampling import INPUTS
from heatsink.design import CHIP_POWER_W, AMBIENT_TEMP_C

warnings.filterwarnings("ignore", category=ConvergenceWarning)
RNG = 0

# ---- chart styling (shared palette: see dataviz reference) -----------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # fixed slot order
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10.5,
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
})


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
train = pd.read_csv("data/dataset_train.csv")
test = pd.read_csv("data/dataset_test.csv")
X_train, X_test = train[INPUTS].to_numpy(), test[INPUTS].to_numpy()
R_train, R_test = train["R_th_K_per_W"].to_numpy(), test["R_th_K_per_W"].to_numpy()
y_train = np.log(R_train)          # learn log(R_th); convert back with exp()


# ---------------------------------------------------------------------------
# 2. The six models, simplest first. make_pipeline chains "scale -> model"
#    so scaling is learned from training data only (no peeking at the test set).
# ---------------------------------------------------------------------------
def make_models():
    gp_kernel = (ConstantKernel(1.0) * Matern(length_scale=np.ones(5), nu=2.5)
                 + WhiteKernel(1e-5))
    return {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Polynomial (degree 3)": make_pipeline(StandardScaler(), PolynomialFeatures(3),
                                               Ridge(alpha=1e-3)),
        "Random forest": RandomForestRegressor(n_estimators=300, random_state=RNG),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05,
                                                           random_state=RNG),
        "Neural network (MLP)": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 64, 64), max_iter=5000, alpha=1e-5,
                         learning_rate_init=3e-3, random_state=RNG)),
        "Gaussian process": make_pipeline(
            StandardScaler(),
            GaussianProcessRegressor(kernel=gp_kernel, normalize_y=True,
                                     n_restarts_optimizer=2, random_state=RNG)),
    }


def pct_errors(model, X, R_true):
    R_pred = np.exp(model.predict(X))
    return 100 * np.abs(R_pred - R_true) / R_true, R_pred


# ---------------------------------------------------------------------------
# 3. Train on all 1000, score on the 200 unseen test designs
# ---------------------------------------------------------------------------
print("=== Model comparison: trained on 1000 designs, tested on 200 unseen designs ===")
results, fitted = [], {}
for name, model in make_models().items():
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0

    err, R_pred = pct_errors(model, X_test, R_test)
    t0 = time.perf_counter()
    for _ in range(20):                                   # timing: predict 200 x 20
        model.predict(X_test)
    us_per_design = 1e6 * (time.perf_counter() - t0) / (20 * len(X_test))

    ss_res = np.sum((R_test - R_pred) ** 2)
    ss_tot = np.sum((R_test - R_test.mean()) ** 2)
    results.append({
        "model": name,
        "mean_error_pct": err.mean(),
        "p95_error_pct": np.percentile(err, 95),
        "max_error_pct": err.max(),
        "R2": 1 - ss_res / ss_tot,
        "T_mae_C_at_40W": np.mean(np.abs(R_pred - R_test)) * CHIP_POWER_W,
        "train_time_s": fit_s,
        "predict_us": us_per_design,
    })
    fitted[name] = model
    print(f"  {name:24s} mean err {err.mean():6.2f} %   max {err.max():6.2f} %   "
          f"R2 {results[-1]['R2']:.4f}   T error {results[-1]['T_mae_C_at_40W']:.2f} C")

res = pd.DataFrame(results).sort_values("mean_error_pct").reset_index(drop=True)
Path("results").mkdir(exist_ok=True)
res.round(4).to_csv("results/05_model_comparison.csv", index=False)
best_name = res.loc[0, "model"]
best = fitted[best_name]
fea_time = train["solve_time_s"].mean()
print(f"\nBest model: {best_name}")
print(f"  FEA: {fea_time * 1e3:.0f} ms per design   surrogate: "
      f"{res.loc[0, 'predict_us']:.1f} us per design   "
      f"-> {fea_time / (res.loc[0, 'predict_us'] * 1e-6):,.0f}x faster")


# ---------------------------------------------------------------------------
# 4. Learning curve: retrain on growing subsets, always test on the same 200
# ---------------------------------------------------------------------------
SIZES = [25, 50, 100, 200, 400, 700, 1000]
CURVE_MODELS = ["Gaussian process", "Neural network (MLP)", "Polynomial (degree 3)",
                "Gradient boosting"]
print("\n=== Learning curve (mean % error on the 200 test designs) ===")
rng = np.random.default_rng(RNG)
order = rng.permutation(len(X_train))     # same nested subsets for every model
curve = {m: [] for m in CURVE_MODELS}
for n in SIZES:
    idx = order[:n]
    row = []
    for m in CURVE_MODELS:
        model = make_models()[m]
        model.fit(X_train[idx], y_train[idx])
        e = pct_errors(model, X_test, R_test)[0].mean()
        curve[m].append(e)
        row.append(f"{m.split(' (')[0]} {e:5.2f}%")
    print(f"  n = {n:4d}:  " + "   ".join(row))
pd.DataFrame(curve, index=pd.Index(SIZES, name="n_train")).round(4).to_csv(
    "results/05_learning_curve.csv")


# ---------------------------------------------------------------------------
# 5. Surrogate vs ANSYS directly (the 4 validated designs)
# ---------------------------------------------------------------------------
ans = pd.read_csv("data/ansys_validation.csv")
X_ans = ans[INPUTS].to_numpy()
T_pred = AMBIENT_TEMP_C + CHIP_POWER_W * np.exp(best.predict(X_ans))
print(f"\n=== {best_name} vs ANSYS Mechanical ===")
for dp, t_a, t_p in zip(ans["design_point"], ans["ansys_T_max_C"], T_pred):
    print(f"  {dp}: ANSYS {t_a:8.3f} C   surrogate {t_p:8.3f} C   "
          f"diff {100 * (t_p - t_a) / (t_a - AMBIENT_TEMP_C):+.2f} % of temperature rise")


# ---------------------------------------------------------------------------
# 6. Save the best model (retrained on all 1000) for the optimiser
# ---------------------------------------------------------------------------
Path("models").mkdir(exist_ok=True)
joblib.dump({"model": best, "name": best_name, "inputs": INPUTS,
             "target": "log(R_th_K_per_W)"}, "models/surrogate.joblib")
print("\nSaved models/surrogate.joblib")


# ---------------------------------------------------------------------------
# 7. Plots
# ---------------------------------------------------------------------------
# 7a. Model comparison: one measure, one colour, sorted best -> worst.
fig, ax = plt.subplots(figsize=(8, 4.2))
r = res.iloc[::-1]
ax.barh(r["model"], r["mean_error_pct"], color=SERIES[0], height=0.55)
for y, v in enumerate(r["mean_error_pct"]):
    ax.text(v, y, f"  {v:.2f} %", va="center", color=INK2, fontsize=10)
ax.set_xlabel("Mean error in thermal resistance on 200 unseen designs [%]")
ax.set_xlim(0, r["mean_error_pct"].max() * 1.22)
ax.grid(axis="y", visible=False)
ax.set_title("Surrogate model accuracy (trained on 1000 FEA runs)", loc="left",
             color=INK, fontsize=12)
fig.tight_layout()
fig.savefig("results/05_model_comparison.png", dpi=150)

# 7b. Parity plot for the best model: predicted vs FEA, with +/- 2 % band.
_, R_pred = pct_errors(best, X_test, R_test)
fig, ax = plt.subplots(figsize=(5.6, 5.4))
lo, hi = 0.2, 8.5
xx = np.array([lo, hi])
ax.fill_between(xx, xx * 0.98, xx * 1.02, color=GRID, label="± 2 % band", zorder=1)
ax.plot(xx, xx, color=MUTED, lw=1, zorder=2)
ax.scatter(R_test, R_pred, s=26, color=SERIES[0], edgecolor=SURFACE, linewidth=0.8,
           zorder=3, label="Test designs (200)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ticks = [0.3, 0.5, 1, 2, 3, 5, 8]
for axis in (ax.xaxis, ax.yaxis):          # plain numbers instead of 3x10^-1 labels
    axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("R_th from FEA [K/W]")
ax.set_ylabel(f"R_th predicted by {best_name} [K/W]")
ax.set_title(f"{best_name}: mean error {res.loc[0, 'mean_error_pct']:.2f} %",
             loc="left", color=INK, fontsize=12)
ax.legend(frameon=False, loc="upper left", labelcolor=INK2)
fig.tight_layout()
fig.savefig("results/05_parity_best.png", dpi=150)

# 7c. Learning curve: 4 series, fixed colour order, direct labels + legend.
fig, ax = plt.subplots(figsize=(8, 4.8))
for i, m in enumerate(CURVE_MODELS):
    ax.plot(SIZES, curve[m], color=SERIES[i], lw=2, marker="o", ms=5,
            markeredgecolor=SURFACE, label=m)
    ax.annotate(m.split(" (")[0], (SIZES[-1], curve[m][-1]), xytext=(8, 0),
                textcoords="offset points", va="center", color=INK2, fontsize=9.5)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(SIZES); ax.set_xticklabels([str(s) for s in SIZES])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
yt = [0.1, 0.3, 1, 3, 10, 30]
ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(yt))
ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g} %" for t in yt]))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel("Mean error on 200 unseen designs")
ax.set_xlim(20, 2200)
ax.set_xlabel("Number of FEA simulations used for training")
ax.set_title("How many simulations does the surrogate need?", loc="left",
             color=INK, fontsize=12)
ax.legend(frameon=False, loc="upper right", labelcolor=INK2)
fig.tight_layout()
fig.savefig("results/05_learning_curve.png", dpi=150)

print("Plots saved: results/05_model_comparison.png, 05_parity_best.png, 05_learning_curve.png")
