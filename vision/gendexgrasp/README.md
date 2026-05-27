# GenDexGrasp Subset For WUJI

This directory is a minimal GenDexGrasp runtime subset for the WUJI visual grasp chain. It is intentionally not a full mirror of the original GenDexGrasp repository.

Main entry points:

```bash
python tools/inf_cvae_single_object.py --num_samples 16
python run_grasp_gen.py --robot_name WUJI --object_id 0
python filter_grasps.py --tra_dirs <tra_dir> --output <output_dir>
```

From the workspace root, prefer the wrapper scripts in `scripts/` because they set `PYTHONPATH` and working directory consistently.

Default object:

```text
ycb+water_sldasm_v2_repo_centered
```

Default generated trajectory directory:

```text
logs_gen/SqrtFullRobots-sharp_lift_water_sldasm_v2_repo/ood-WUJI-water_sldasm_v2/align_dist/tra_dir/
```
