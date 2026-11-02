#!/bin/bash
#SBATCH --job-name=ncl-unit-sharing
#SBATCH --partition=physics
#SBATCH --account=adshead
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/idas3/ncl_projected_20261008_v1/logs/within-network-%j.out
set -euo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /scratch/idas3/ncl_projected_20261008_v1
runtime/bin/python -u within_network.py --root /scratch/idas3/ncl_projected_20261008_v1
