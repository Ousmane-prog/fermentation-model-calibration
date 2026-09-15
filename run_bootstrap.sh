#!/bin/bash
#SBATCH --job-name=model's parameters estimation via bootstrap
#SBATCH --partition=cpu-dedicated
#SBATCH -A dedicated-cpu@inrae
#SBATCH --cpus-per-task=50
#SBATCH --mem=50G
#SBATCH --time=6:00:00
# SBATCH --output=bootstrap_%j.out
# SBATCH --error=bootstrap_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ousmane-junior.sane@inrae.fr

# Load required modules
module load io-local
module load SciPy-bundle/2025.07-gfbf-2025b

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python bootstrap_fermentation_algo.py