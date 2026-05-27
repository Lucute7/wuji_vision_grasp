# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""objects 子包公共导出。"""

from ._base import GraspObjectCfg
from .nongfu_bottle import NONGFU_BOTTLE_CFG
from .water_sldasm_v2 import WATER_SLDASM_V2_CFG

__all__ = [
    "GraspObjectCfg",
    "NONGFU_BOTTLE_CFG",
    "WATER_SLDASM_V2_CFG",
]
