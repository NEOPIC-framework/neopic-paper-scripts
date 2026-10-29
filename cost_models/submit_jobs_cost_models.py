#!/usr/bin/env python3
"""
Cost study: inference time of NEOPIC for different numbers of Fourier layers L,
channel widths d_v and Fourier modes m (kX = kY = kZ = m, i.e. 2m modes per
direction), all cut out of one trained checkpoint (L = 4, d_v = 32, m = 16) with
make_subset_checkpoint.py.

For every combination (and particle number) this script creates
    <BASE_DIR>/L<L>_dv<dv>_m<m>/N<Np>/config.yaml
    <BASE_DIR>/L<L>_dv<dv>_m<m>/N<Np>/jobscript.sh
and submits the job (SUBMIT = True). The job first writes the subset checkpoint
model_subset.pt into its own directory (skipped for the trained architecture,
which uses the original checkpoint), then runs eval.py. The time per step is
printed by pic_plotter.py ("Average acceleration time per iteration: ... millisec")
and collected afterwards with collect_cost_models.py.

Edit the settings below (paths, account, combinations) before running.
"""

import copy
import os
import shutil
import subprocess

from pathlib import Path

import yaml

# ----------------------------
# Settings
# ----------------------------
BASE_DIR = os.path.abspath(os.environ.get("NEOPIC_COST_DIR", "3D_NUFFT_cost_models"))
TEMPLATE_YAML = "electrostatic_plasma3d_pic.yaml"          # template (model + eval + testCases)
# eval.py of the operator_learning checkout at tag neopic-arxiv-v1-nufft
EVAL_SCRIPT = os.path.abspath(os.environ.get("NEOPIC_EVAL_SCRIPT", "operator_learning/scripts/pic_eval/eval.py"))
PYTHON = "python3"
# root of the operator_learning repository (contains operator_learning/ and training/);
# eval.py lives in <repo>/scripts/pic_eval/, so it is two levels above it
REPO_DIR = str(Path(EVAL_SCRIPT).resolve().parents[2])
# make_subset_checkpoint.py: the copy next to eval.py if there, else the one in this folder
SUBSET_SCRIPT = os.path.join(os.path.dirname(EVAL_SCRIPT), "make_subset_checkpoint.py")
if not os.path.exists(SUBSET_SCRIPT):
    SUBSET_SCRIPT = os.path.abspath("make_subset_checkpoint.py")

LAYERS = [2, 3, 4]
WIDTHS = [8, 16, 32]
MODES = [16, 8]                     # m: 2m modes per direction (trained: 16)
NPARTICLES = [1_000_000]            # add more N_p if wanted, e.g. [163840, 1_000_000, 8_000_000]

SBATCH = """#!/bin/bash -x
#SBATCH --account=pepcexa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=inference.out
#SBATCH --error=inference.err
#SBATCH --time=00:30:00
#SBATCH --partition=dc-gpu
#SBATCH --gres=gpu:1
"""

SUBMIT = True
# SUBMIT = False


# ----------------------------
def tag(L, dv, m):
    return f"L{L}_dv{dv}_m{m}"


def main():
    with open(TEMPLATE_YAML) as f:
        template = yaml.safe_load(f)
    trained_ckpt = template["train"]["checkpoint"]
    tm = template["model"]
    print(f"trained checkpoint: {trained_ckpt}")
    print(f"operator_learning repository: {REPO_DIR}")
    print(f"subset script: {SUBSET_SCRIPT}")
    print(f"template model: n_layers={tm['n_layers']} dv={tm['dv']} kX={tm['kX']}")

    for L in LAYERS:
        for dv in WIDTHS:
            for m in MODES:
                for n_p in NPARTICLES:
                    run_dir = os.path.join(BASE_DIR, tag(L, dv, m), f"N{n_p}")
                    os.makedirs(run_dir, exist_ok=True)

                    cfg = copy.deepcopy(template)
                    cfg["model"].update(n_layers=L, dv=dv, kX=m, kY=m, kZ=m)
                    cfg["eval"]["nParticle"] = int(n_p)
                    cfg["eval"]["evalDir"] = os.path.abspath(run_dir)

                    # the trained architecture (L = 4, d_v = 32, m = 16) uses the original checkpoint
                    # (assumes the template yaml lists the trained architecture apart from n_layers/dv/k)
                    is_trained = (L, dv, m) == (4, 32, 16)
                    ckpt = trained_ckpt if is_trained else os.path.join(run_dir, "model_subset.pt")
                    cfg["train"]["checkpoint"] = ckpt

                    yaml_file = os.path.join(run_dir, "config.yaml")
                    with open(yaml_file, "w") as f:
                        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

                    lines = [SBATCH, ""]
                    if not is_trained:
                        lines += [f"# subset checkpoint L={L}, dv={dv}, m={m} from the trained model",
                                  f"if [ ! -f {ckpt} ]; then",
                                  f"  {PYTHON} {SUBSET_SCRIPT} --config config.yaml "
                                  f"--checkpoint {trained_ckpt} --out {ckpt} --repo {REPO_DIR} || exit 1",
                                  "fi", ""]
                    lines += [f"srun {PYTHON} {EVAL_SCRIPT} --config config.yaml", ""]
                    job = os.path.join(run_dir, "jobscript.sh")
                    with open(job, "w") as f:
                        f.write("\n".join(lines))

                    if SUBMIT:
                        print(f"Submitting {tag(L, dv, m)} N={n_p}")
                        subprocess.run(["sbatch", job], cwd=run_dir)
                    else:
                        print(f"Prepared {run_dir}")


if __name__ == "__main__":
    main()
