#!/usr/bin/env python3

import os
import shutil
import subprocess
import yaml
import copy


# ----------------------------
# Settings
# ----------------------------

base_dir = os.path.abspath(os.environ.get("NEOPIC_RUN_DIR", "2D_mini_apps_different_methods_test"))

template_yaml = "template/config.yaml"
template_jobscript = "template/jobscript.sh"

eval_resolutions = {
    "0p02": 0.02,
    "0p01": 0.01,
    "0p005": 0.005,
    "0p0025": 0.0025,
    "0p00125": 0.00125,
    "0p000625": 0.000625,
    "0p0003125": 0.0003125,
}


submit_jobs = True
#submit_jobs = False


# ----------------------------
# Read template yaml
# ----------------------------

with open(template_yaml, "r") as f:
    template_config = yaml.safe_load(f)


# ----------------------------
# Generate runs
# ----------------------------


for eval_name, dt in eval_resolutions.items():

    run_dir = os.path.join(
        base_dir,
        f"model_evaluations/cyclotron/dt_convergence/eval_{eval_name}"
    )



    os.makedirs(
        run_dir,
        exist_ok=True
    )


    # Deep copy because yaml is nested
    config = copy.deepcopy(template_config)


    # Modify only the following entries

    config["eval"]["dt"] = dt
    # particle output at t = 0, 0.1, 0.2, ... for every dt
    config["eval"]["saveEvery"] = int(round(0.1 / dt))

    config["eval"]["evalDir"] = os.path.abspath(
        run_dir
    )

    yaml_file = os.path.join(
        run_dir,
        "config.yaml"
    )

    with open(yaml_file, "w") as f:
        yaml.dump(
            config,
            f,
            default_flow_style=False,
            sort_keys=False
        )


    # Copy jobscript

    jobscript = os.path.join(
        run_dir,
        "jobscript.sh"
    )

    shutil.copy(
        template_jobscript,
        jobscript
    )


    # Submit

    if submit_jobs:

        print(
            f"Submitting {eval_name}"
        )

        subprocess.run(
            ["sbatch", jobscript],
            cwd=run_dir
        )

    else:

        print(
            f"Prepared {run_dir}"
        )
