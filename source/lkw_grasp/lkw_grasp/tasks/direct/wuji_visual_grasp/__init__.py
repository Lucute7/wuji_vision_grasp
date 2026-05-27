# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Wuji visual grasp environment.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Lkw-Wuji-Visual-Grasp-Direct-v0",
    entry_point=f"{__name__}.wuji_visual_grasp_env:WujiVisualGraspEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.wuji_visual_grasp_env_cfg:WujiVisualGraspEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WujiVisualGraspPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)


class _NoObjectCfg:
    """debug_no_object=True 的配置覆盖，按需实例化避免导入循环。"""
    pass


def _make_no_object_cfg():
    from .wuji_visual_grasp_env_cfg import WujiVisualGraspEnvCfg
    cfg = WujiVisualGraspEnvCfg()
    cfg.debug_no_object = True
    return cfg


gym.register(
    id="Lkw-Wuji-Visual-Grasp-NoObject-Direct-v0",
    entry_point=f"{__name__}.wuji_visual_grasp_env:WujiVisualGraspEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}:_make_no_object_cfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:WujiVisualGraspPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
