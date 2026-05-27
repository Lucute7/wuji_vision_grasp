# GenDexGrasp Vision Chain

This workspace keeps the GenDexGrasp visual grasp generator isolated from the IsaacLab runtime. The IsaacLab task does not import the vision code directly; it only consumes exported `tra-*.pt` grasp prior records.

## Included Chain

The packaged subset is under:

```text
vision/gendexgrasp/
```

It contains the pieces needed for the current WUJI water-object chain:

```text
tools/inf_cvae_single_object.py      # CVAE contact-map inference for one object
run_grasp_gen.py                     # AdamGrasp optimization for WUJI
filter_grasps.py                     # optional candidate filtering
utils/, utils_model/, utils_data/    # runtime support code
thirdparty/pytorch_kinematics/       # modified kinematics dependency
ckpts/SqrtFullRobots/weights/        # PointNetCVAE weight file
data/urdf/WUJI/                      # WUJI hand URDF and meshes
data/urdf/contact_WUJI.json          # WUJI contact points
data/object/ycb/water_sldasm_v2_repo_centered/
```

Large unrelated GenDexGrasp datasets, old robot hands, broad logs, and unrelated experiments are intentionally not copied.

## Environment Boundary

Use separate environments:

```text
IsaacLab Docker/env  -> training and play scripts under source/lkw_grasp
GenDexGrasp Conda    -> vision/gendexgrasp contact-map and grasp generation
```

The handoff artifact is a PyTorch record:

```text
vision/gendexgrasp/logs_gen/.../tra_dir/tra-ycb+water_sldasm_v2_repo_centered-*.pt
```

Each record stores `q_tra`, `energy`, `object_name`, and `i_sample`. The optimized `q` is `[xyz, rot6d, 20 WUJI joints]` in the GenDex object-frame convention. The IsaacLab task uses these files as grasp priors, not as the deployed 26-D policy action.

## Setup

```bash
cd /home/lkw/桌面/lkw_grasp
./scripts/gendexgrasp_setup_env.sh
conda activate gendexgrasp
```

If an existing compatible Conda environment is already active, skip setup and run scripts with that Python. To override the Python executable:

```bash
GENDEX_PYTHON=/path/to/python ./scripts/gendex_cvae_in_conda.sh --num_samples 1
```

## Run The Water Chain

Generate contact maps:

```bash
./scripts/gendex_cvae_in_conda.sh --num_samples 16
```

Generate WUJI grasp trajectories:

```bash
./scripts/gendex_grasp_gen_in_conda.sh --max_iter 100 --num_particles 32
```

Or run both steps with the default water object:

```bash
./scripts/gendex_water_pipeline.sh
```

For a short smoke run:

```bash
GENDEX_NUM_SAMPLES=1 GENDEX_MAX_ITER=2 GENDEX_NUM_PARTICLES=2 ./scripts/gendex_water_pipeline.sh
```

## Export To IsaacLab Priors

After grasp generation, copy the best records into the IsaacLab task prior folder:

```bash
python scripts/export_gendex_priors.py --top_k 8
```

Default output:

```text
source/lkw_grasp/lkw_grasp/tasks/direct/wuji_visual_grasp/prior_tra/gendex_water_sldasm_v2/
```

Then train or smoke-test IsaacLab with the exported prior set:

```bash
WUJI_GRASP_QTRA_PRIOR_SET=gendex_water_sldasm_v2 \
  ./scripts/train_in_docker.sh --num_envs 1 --max_iterations 1 --headless
```

`WUJI_GRASP_QTRA_PRIOR_SET` is translated by the Docker wrappers to the matching in-container prior directory. You can also pass an explicit `WUJI_GRASP_QTRA_PRIOR_DIR`; host paths under this workspace are translated to `/workspace/lkw_grasp/...`.
