#!/bin/bash
# Teacher-forcing error analysis (needs one GPU).
# Submit from the directory where results should be written:
#     sbatch /path/to/python_scripts/run_teacher_forcing.sbatch [extra args]
# e.g. sbatch run_teacher_forcing.sbatch --eval-suffix _seed2
#SBATCH --job-name=neopic_tf
#SBATCH --account=<your_account>
#SBATCH --partition=<gpu_partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=neopic_tf_%j.out

# --- environment (adapt) -----------------------------------------------
# module load ...
# source /path/to/venv/bin/activate

SCRIPT_DIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}' | awk '{print $1}')")
srun python "$SCRIPT_DIR/../teacher_forcing.py" all --time-history "$@"
# The same raw data can be re-plotted with the other normalization:
srun python "$SCRIPT_DIR/../teacher_forcing.py" plot --e-norm relative "$@"
