# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""single_nongfu_bottle 预设：单物体农夫山泉瓶训练。

训练特点
--------
* 单物体：所有 env 训练同一个 nongfu_bottle
* ranked .pt 先验：目录内 rank*.pt 文件组成同一物体的多手势 prior 池
"""

from ..objects import NONGFU_BOTTLE_CFG

# ─── 训练配置 ─────────────────────────────────────────────────────────────────
OBJECT_CFG = NONGFU_BOTTLE_CFG
