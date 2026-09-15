"""
Bootstrap calibration workflow.

This script:
1. Defines the calibration fermentations.
2. Generates bootstrap samples with replacement.
3. Calibrates the model on each bootstrap sample in parallel.
4. Saves parameter estimates to CSV.
"""

from __future__ import annotations

import time
from multiprocessing import Pool, Value, Lock
import numpy as np
import pandas as pd
import os

import calibration_model as model
from calibration_model import CalibrationConfig

# Configuration
RANDOM_SEED = 42
N_BOOT = 500  # Start with 10 for testing; increase for production
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 20))
PATH_DATA = './donnees'
PARAM_FILE = "./param_CCM_model.pickle"
METHOD_NAME = "Nelder-Mead"
OUTPUT_CSV = "./bootstrap_parameters.csv"

# Calibration experiments
NO_CALIB = [1, 2, 3, 4, 6, 7, 9, 10, 11] 

# Initial parameter guess
PARAM0 = (50, 0.45, 50, 150, 30)

# Global counter for progress tracking
counter = None
counter_lock = None


def worker_bootstrap(args):
    """
    One bootstrap calibration, executed in a worker process.
    
    Args:
        args: Tuple of (bootstrap_id, random_seed, initial_params)
    
    Returns:
        Dictionary with calibration results
    """
    b, seed, param_start = args
    t_start = time.time()

    # Initialize model in this worker process
    cfg = CalibrationConfig(
        path_data=PATH_DATA,
        param_file=PARAM_FILE,
        method_name=METHOD_NAME,
        random_seed=RANDOM_SEED,
        param0=param_start,
        xatol=1e-4,
        maxiter=5000,
        maxfev=5000,
    )
    model.initialize(cfg)

    # Generate bootstrap sample with replacement
    rng = np.random.default_rng(seed)
    sample = rng.choice(NO_CALIB, size=len(NO_CALIB), replace=True).astype(int).tolist()

    # Calibrate on this sample
    result = model.calibrate(sample, param0=param_start, bootstrap_mode=True)
    elapsed = time.time() - t_start

    # Update progress counter
    with counter_lock:
        counter.value += 1
        done = counter.value

    print(
        f"[{done}/{N_BOOT}] bootstrap={b} | "
        f"time={elapsed:.1f}s | success={result.success} | cost={result.fun:.6g}",
        flush=True,
    )

    # Return results
    return {
        "bootstrap_id": b,
        "success": result.success,
        "cost": float(result.fun),
        "p1_transition": float(result.x[0]),
        "p2_hIAA_1": float(result.x[1]),
        "p3_hIAA_2": float(result.x[2]),
        "p4_kIAA": float(result.x[3]),
        "sample": str(sample),
        "elapsed_s": elapsed,
    }


def main():
    """
    Run bootstrap calibration in parallel and save results to CSV.
    """
    global counter, counter_lock
    
    print(f"Starting bootstrap calibration with {N_BOOT} replicates using {N_JOBS} jobs")
    print(f"Calibration set: {NO_CALIB}")
    print(f"Output file: {OUTPUT_CSV}")
    print()

    # Initialize global counter for progress tracking
    counter = Value('i', 0)
    counter_lock = Lock()

    # Prepare work items
    work_items = []
    for b in range(N_BOOT):
        seed = RANDOM_SEED + b
        work_items.append((b, seed, PARAM0))

    # Run bootstrap in parallel
    start_time = time.time()
    with Pool(N_JOBS) as pool:
        results = pool.map(worker_bootstrap, work_items)
    total_time = time.time() - start_time

    # Convert results to DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ Results saved to: {OUTPUT_CSV}")
    print(f"✓ Total time: {total_time:.1f}s ({total_time/N_BOOT:.1f}s per bootstrap)")
    
    # Print summary statistics
    print("\nSummary Statistics:")
    print(f"  Successful calibrations: {df['success'].sum()}/{N_BOOT}")
    print(f"  Mean cost: {df['cost'].mean():.6g} (std: {df['cost'].std():.6g})")
    print(f"\nParameter Statistics:")
    print(f"  transition: {df['p1_transition'].mean():.4f} ± {df['p1_transition'].std():.4f}")
    print(f"  hIAA_1:     {df['p2_hIAA_1'].mean():.4f} ± {df['p2_hIAA_1'].std():.4f}")
    print(f"  hIAA_2:     {df['p3_hIAA_2'].mean():.4f} ± {df['p3_hIAA_2'].std():.4f}")
    print(f"  kIAA:       {df['p4_kIAA'].mean():.4f} ± {df['p4_kIAA'].std():.4f}")
    
    return df


if __name__ == "__main__":
    main()