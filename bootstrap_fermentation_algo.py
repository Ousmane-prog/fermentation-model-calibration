"""
Bootstrap calibration workflow.

This script:
1. Defines the calibration fermentations.
2. Generates bootstrap samples with replacement.
3. Calibrates the model on each bootstrap sample in parallel.
4. Saves parameter estimates to bootstrap_results.csv.

Plotting (parameter histograms, prediction envelopes) is done separately
by bootstrap_plots.py, run after this script has produced its CSV.
"""

from __future__ import annotations

import time
from multiprocessing import Pool, Value, Lock

import numpy as np
import pandas as pd

import calibration_model as model
from calibration_model import CalibrationConfig


# ---------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------
RANDOM_SEED = 42
N_BOOT = 500
N_JOBS = 20
PATH_DATA = './donnees'
PARAM_FILE = "./param_CCM_model.pickle"
METHOD_NAME = "Nelder-Mead"

# Calibration subset: same fermentations as calib_new.py, no validation split.
NO_CALIB = [1, 2, 3, 4, 6, 7, 9, 10, 11, 12, 20]

print(f"Calibration set ({len(NO_CALIB)} experiments): {NO_CALIB}")



# If True, first fit once on NO_CALIB and use that optimum as the bootstrap initial point.
# If False, all bootstrap optimizations start from PARAM0.
START_FROM_FULL_CALIBRATION = False
PARAM0 = np.array([50, 0.45, 50, 150, 30], dtype=float)

counter = Value("i", 0)
counter_lock = Lock()


def worker_bootstrap(args):

    b, seed, param_start = args
    t_start = time.time()

    # ---------------------------------------------------------
    # Initialize model
    # ---------------------------------------------------------
    cfg = CalibrationConfig(
        path_data=PATH_DATA,
        param_file=PARAM_FILE,
        method_name=METHOD_NAME,
        random_seed=RANDOM_SEED,
        param0=tuple(PARAM0),
        xatol=1e-2,
        maxiter=5000,
        maxfev=5000,
    )

    model.initialize(cfg)

    # ---------------------------------------------------------
    # Bootstrap sampling
    # ---------------------------------------------------------
    rng = np.random.default_rng(seed)

    sample = rng.choice(
        NO_CALIB,
        size=len(NO_CALIB),
        replace=True
    ).astype(int).tolist()

    # ---------------------------------------------------------
    # Calibration on bootstrap sample
    # ---------------------------------------------------------
    result = model.calibrate(
        sample,
        param0=param_start,
        bootstrap_mode=True
    )

    cost_calib = float(result.fun)

    elapsed = time.time() - t_start

    # ---------------------------------------------------------
    # Progress monitoring
    # ---------------------------------------------------------
    with counter_lock:

        counter.value += 1
        done = counter.value

    print(
        f"[{done}/{N_BOOT}] "
        f"boot={b} | "
        f"time={elapsed:.1f}s | "
        f"success={result.success} | "
        f"Jcalib={cost_calib:.6g}",
        flush=True,
    )

    # ---------------------------------------------------------
    # Return
    # ---------------------------------------------------------
    return {

        "bootstrap": b,

        "success": result.success,

        "cost_calib": cost_calib,

        "p1_transition": float(result.x[0]),
        "p2_hIAA": float(result.x[1]),
        "p3_kIAA_1": float(result.x[2]),
        "p4_kIAA_2": float(result.x[3]),
        "p5_kIAA_3": float(result.x[4]),

        "sample": sample,

        "elapsed_s": elapsed,
    }

def main() -> None:
    total_start = time.time()

    cfg = CalibrationConfig(
        path_data=PATH_DATA,
        param_file=PARAM_FILE,
        method_name=METHOD_NAME,
        random_seed=RANDOM_SEED,
        param0=tuple(PARAM0),
        xatol=1e-2,
        maxiter=5000,
        maxfev=5000,
    )
    model.initialize(cfg)

    print(f"Calibration set ({len(NO_CALIB)} experiments): {NO_CALIB}")
    print(f"N_BOOT={N_BOOT}, N_JOBS={N_JOBS}")

    if START_FROM_FULL_CALIBRATION:
        print("Running one full calibration to initialize bootstrap...")
        res0 = model.calibrate(NO_CALIB, param0=tuple(PARAM0), bootstrap_mode=False)
        param_start = tuple(float(x) for x in res0.x)
        print(f"Initial full calibration cost={res0.fun:.6g}, params={param_start}")
    else:
        param_start = tuple(float(x) for x in PARAM0)

    seeds = [RANDOM_SEED + 1000 + b for b in range(N_BOOT)]
    args = [(b + 1, seeds[b], param_start) for b in range(N_BOOT)]

    print("Starting parallel bootstrap...")
    with Pool(processes=N_JOBS) as pool:
        bootstrap_results = pool.map(worker_bootstrap, args)

    df_boot = pd.DataFrame(bootstrap_results)
    df_boot.to_csv("bootstrap_results.csv", index=False)
    print("Saved: bootstrap_results.csv")

    # print("\nBootstrap summary:")
    # print(df_boot[["cost_calib", "p1_transition", "p2_hIAA", "p3_kIAA_1", "p4_kIAA_2", "p5_kIAA_3", "elapsed_s"]].describe())

    elapsed = time.time() - total_start
    # print(f"\nTotal runtime: {elapsed / 3600:.2f} h")
    # print("Done. Run bootstrap_plots.py to build the histograms and prediction envelopes.")


if __name__ == "__main__":
    main()
