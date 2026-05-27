# Migration Notes

The task was extracted from IsaacLab's in-tree path:

```text
source/isaaclab_tasks/isaaclab_tasks/direct/allegro_visual_grasp
```

into an external package path:

```text
source/lkw_grasp/lkw_grasp/tasks/direct/wuji_visual_grasp
```

Main renames:

```text
AllegroVisualGraspEnv    -> WujiVisualGraspEnv
AllegroVisualGraspEnvCfg -> WujiVisualGraspEnvCfg
Isaac-Allegro-Visual-Grasp-Direct-v0 -> Lkw-Wuji-Visual-Grasp-Direct-v0
allegro_visual_grasp    -> wuji_visual_grasp
```

Assets now live in the external package under `lkw_grasp/assets/models`. Runtime path resolution first uses `WUJI_ASSET_ROOT`, then package-local assets.
