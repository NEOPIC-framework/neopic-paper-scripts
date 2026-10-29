#!/bin/bash
# In-loop error analysis (CPU only, reads the HDF5 outputs of the NEOPIC/PIF runs).
# Submit from the directory that contains 50k/, 100k/, ..., 800k/ (BASE_DIR):
#     sbatch /path/to/python_scripts/run_in_loop.sbatch [extra args]
# e.g. sbatch run_in_loop.sbatch --study wavenumbers miniapps --reference cic hifi
#SBATCH --job-name=neopic_inloop
#SBATCH --account=<your_account>
#SBATCH --partition=<cpu_partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=neopic_inloop_%j.out

# --- environment (adapt) -----------------------------------------------
# module load ...
# source /path/to/venv/bin/activate

SCRIPT_DIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}' | awk '{print $1}')")
srun python "$SCRIPT_DIR/../in_loop.py" all --base-dir . "$@"
srun python "$SCRIPT_DIR/../in_loop.py" plot --base-dir . --e-norm relative "$@"
