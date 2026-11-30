"""
04_generate_dataset.py - build the machine learning dataset with the validated
Python FEA solver.

WHY PYTHON AND NOT ANSYS FOR THE BULK DATA?
-------------------------------------------
The Python solver was checked against ANSYS Mechanical on 4 designs
(data/ansys_validation.csv): the max temperature agrees to within 0.01 degC and
the mass exactly. It runs a design in ~0.2 s instead of minutes, so we can afford:
  * a TRAINING pool of 1000 designs (enough to study how much data ML needs), and
  * a separate TEST set of 200 designs the models never see during training.

The two sets come from different Latin Hypercubes (different seeds), so the test
designs are genuinely new points, not copies of training points.

Runs in parallel on 4 CPU cores (each worker process has its own gmsh).

Run (from F:\\P1):  .venv\\Scripts\\python.exe 04_generate_dataset.py
Output:  data/dataset_train.csv, data/dataset_test.csv
"""

import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from heatsink.design import HeatSinkDesign
from heatsink.sampling import lhs_designs, INPUTS
from heatsink.simulate import simulate

N_TRAIN = 1000
N_TEST = 200
SEED_TRAIN = 1
SEED_TEST = 2
WORKERS = 4


def run_one(row: dict) -> dict:
    """Simulate one design (this runs inside a worker process)."""
    d = HeatSinkDesign(int(row["n_fins"]), row["fin_thickness_mm"], row["fin_height_mm"],
                       row["base_thickness_mm"], row["h_conv"])
    try:
        r = simulate(d)
        return {**row, "fin_gap_mm": d.fin_gap_mm(), **r, "ok": True}
    except Exception as e:                     # keep going if one design fails
        return {**row, "ok": False, "error": str(e)}


def build(name: str, n: int, seed: int) -> pd.DataFrame:
    designs = lhs_designs(n, seed).to_dict("records")
    t0 = time.perf_counter()
    rows = []
    with Pool(WORKERS) as pool:
        # imap keeps the order and lets us print progress as results arrive.
        for i, res in enumerate(pool.imap(run_one, designs, chunksize=4), start=1):
            rows.append(res)
            if i % 100 == 0 or i == n:
                print(f"  {name}: {i}/{n} done  ({time.perf_counter() - t0:.0f} s)")
    df = pd.DataFrame(rows)
    failed = (~df["ok"]).sum()
    if failed:
        print(f"  WARNING: {failed} {name} designs failed; they are dropped.")
    df = df[df["ok"]].drop(columns=["ok"] + (["error"] if "error" in df else []))
    return df.reset_index(drop=True)


if __name__ == "__main__":       # required on Windows when using multiprocessing
    Path("data").mkdir(exist_ok=True)
    t_all = time.perf_counter()

    print(f"Simulating {N_TRAIN} training designs ...")
    train = build("train", N_TRAIN, SEED_TRAIN)
    train.to_csv("data/dataset_train.csv", index=False)

    print(f"Simulating {N_TEST} test designs ...")
    test = build("test", N_TEST, SEED_TEST)
    test.to_csv("data/dataset_test.csv", index=False)

    total = time.perf_counter() - t_all
    print(f"\nDone in {total:.0f} s "
          f"(average {train['solve_time_s'].mean():.2f} s per design per core).")
    print(f"Energy balance error, worst case: "
          f"{max(train['energy_balance_error_pct'].max(), test['energy_balance_error_pct'].max()):.2e} %")
    print("\nTraining data summary:")
    print(train[INPUTS + ["T_max_C", "R_th_K_per_W", "mass_g"]].describe().round(3).to_string())
