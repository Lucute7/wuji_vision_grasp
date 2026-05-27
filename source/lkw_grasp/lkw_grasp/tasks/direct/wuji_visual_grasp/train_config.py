# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""训练物体选择。

当前任务结构固定为“单物体 + 多手势 prior 池”。若要换物体，只需要让
``OBJECT_CFG`` 指向新的 :class:`GraspObjectCfg`。
"""

# ↓ 切换此行即可更换训练场景
from .train_configs.single_water_sldasm_v2 import OBJECT_CFG  # noqa: F401

print(
    "[wuji_visual_grasp.train_config] Imported from "
    f"{__file__} with OBJECT_CFG={OBJECT_CFG.name}"
)
