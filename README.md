<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NEOPIC-framework/neopic-paper-scripts/main/doc/logo/neopic_logo_dark.svg">
    <img alt="NEOPIC" src="https://raw.githubusercontent.com/NEOPIC-framework/neopic-paper-scripts/main/doc/logo/neopic_logo_light.svg" width="360">
  </picture>
</p>

# NEOPIC paper scripts

Post-processing, analysis and figure scripts for the paper
S. Muralikrishnan et al., "NEOPIC: A Neural Operator Framework for Particle-based Kinetic
Plasma Simulations" ([arXiv:2610.40528](https://arxiv.org/abs/2610.40528), v1).

The simulations themselves are run with the NEOPIC code,
[NEOPIC-framework/neopic](https://github.com/NEOPIC-framework/neopic):

- tag `neopic-arxiv-v1`: all results; the run configurations are in `config/neopic_paper/`;
- tag `neopic-arxiv-v1-nufft`: the computational cost measurements (NUFFT).

## Processing chain

1. Runs: `scripts/pic_eval/eval.py` (inference, references) and `scripts/train.py` (training)
   of the code, with the configs of `config/neopic_paper/`. Job submission: `jobs/`,
   `cost_models/submit_jobs_cost_models.py`.
2. Analysis (reads the HDF5/npz output of the runs, writes small `.npz`/`.csv` files):

   | script | analysis |
   |---|---|
   | `teacher_forcing.py` | teacher-forcing error, 2D-2V weak Landau, all trained models x evaluation resolutions (GPU) |
   | `in_loop.py` | in-loop error, 2D-2V weak Landau: particle-number scaling, wave numbers, other mini-apps |
   | `ml_in_the_loop_analysis_different_mini_apps.py` | in-loop error of the 2D-2V multi-app model against PIF, PIC and Barnes-Hut |
   | `dt_convergence.py` | time-step convergence, magnetized electron cloud (cyclotron) |
   | `performance_scalings_2D.py`, `performance_scalings_3D.py` | timings of the field evaluation |
   | `cost_models/collect_cost_models.py` | cost study for different architectures (with `make_subset_checkpoint.py`) |
   | `neopic_error_tools.py` | shared error measures (imported by the scripts above) |

3. Figures: `make_paper_figures.py` makes all figures of the numerical-results section from
   the reduced data (numpy and matplotlib only, no GPU):

   ```bash
   python make_paper_figures.py --data <figures dir> --out <figures dir> [--only <job> ...]
   ```

   jobs: `tf` (teacher forcing), `inloop`, `history`, `general` (in-loop scaling and
   generalization), `multi2d`, `field2d`, `cons2d`, `cyclotron` (2D-2V multi-app model),
   `field3d`, `noise3d`, `cons3d`, `penning` (3D-3V), `timing`, `costmodels` (cost),
   `implicit1d` (1D implicit NEOPIC), `dtconv` (time-step convergence). The expected data
   layout is listed at the top of the script.
4. `schematics/make_schematics.py`: TikZ sources of the two schematic figures.

## Paths

Like the configs, the scripts take paths relative to the folder they are started from;
other locations are given with environment variables:

| variable | used by | default |
|---|---|---|
| `NEOPIC_CODE_ROOT` | `teacher_forcing.py` | none: set it to the root of the `operator_learning` checkout |
| `NEOPIC_MODEL_ROOT` | `teacher_forcing.py` | `particle_weakLandau` |
| `NEOPIC_DATA_ROOT` | `teacher_forcing.py` | `.` (contains `Datasets_2D_electrostatic_plasma/`) |
| `NEOPIC_RUN_DIR` | `jobs/submit_jobs_delta_t_convergence_check_cyclotron.py` | `2D_mini_apps_different_methods_test` |
| `NEOPIC_COST_DIR`, `NEOPIC_EVAL_SCRIPT` | `cost_models/submit_jobs_cost_models.py` | `3D_NUFFT_cost_models`, `operator_learning/scripts/pic_eval/eval.py` |

The SLURM scripts in `jobs/` contain placeholders for account, partition and environment.

## Data

The raw simulation output (HDF5) and the trained models are not included because of their
size; they are available from the corresponding author upon reasonable request.

## Acknowledgement

The project A Neural Operator Framework for Particle-based Kinetic Plasma Simulations - NEOPIC (INF funding code: ZT-I-PF-5-242) underlying this codebase is funded by the Initiative and Networking Fund of the Helmholtz Association in the framework of the Helmholtz AI project call.
