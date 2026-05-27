# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""农夫山泉瓶（nongfu_bottle）抓取物体配置。

物体特性
--------
* 来源：models/object/bottle/nongfu_bottle.usd（由 NFSQID - NFSQPID-1.STL 转换）
* 几何：圆柱形水瓶，直径 ~6 cm，高度 ~22.2 cm
* 当前 STL/USD 仍为临时资产；新 STL 到位后只需要更新 USD 和下方 frame 参数。
* 质量：0.57 kg（满瓶 550 ml，来自 config.yaml）

USD 文件
----------
  models/object/bottle/nongfu_bottle.usd

先验数据
--------
ranked prior 格式：每个 .pt 对应 1 条已筛选抓取姿态：
  nongfu_bottle_rank01_e{energy}.pt  ← 第 1 个手势（energy 最低，首先训练）
  nongfu_bottle_rank02_e{energy}.pt
  nongfu_bottle_rank03_e{energy}.pt

可通过环境变量 ``WUJI_GRASP_PRIOR_DIR`` 指向新生成的先验目录。若目录为空或
不存在，环境会回退到 dummy targets，方便先跑通资产。

抓取先验帧
----------
历史 GenDex q[:3] 对这个瓶子不是直接用 STL raw 原点，而是使用：
* X/Z：瓶身截面的中心轴线
* Y：瓶底圆心（高度从瓶底开始）

而当前 STL/raw mesh 的 bounds 为：
* X ∈ [0.000945, 0.060945]
* Y ∈ [0.000838, 0.222838]
* Z ∈ [0.001116, 0.061116]

因此 raw 局部帧到抓取先验帧的平移偏移为：
  (x_center, y_min, z_center) ≈ (0.030945, 0.000838, 0.031116) m

reset 姿态
----------
这里保留一组保守的侧抓 reset 姿态。新 STL / prior 定稿后可重新标定。
"""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

from ._base import GraspObjectCfg

_TASK_DIR = Path(__file__).resolve().parent.parent

# ranked .pt prior 目录。默认路径可以不存在；新先验建议通过环境变量显式指定。
_PRIOR_DIR = os.environ.get(
    "WUJI_GRASP_PRIOR_DIR",
    str(_TASK_DIR / "ranked_priors" / "nongfu_bottle"),
)

def _resolve_nongfu_usd_path() -> str:
    """Resolve the top-level Nongfu bottle USD across local/dev/container layouts.

    In the user's workflow only ``source/`` is copied into ``/workspace/isaaclab``,
    while assets stay in a separately mounted workspace such as
    ``/workspace/lkw_grasp``.  We therefore probe a small ordered set of
    candidate workspace roots and pick the first existing USD file.
    """

    rel_path = Path("models") / "object" / "bottle" / "nongfu_bottle.usd"

    candidates: list[Path] = []
    env_asset_root = os.environ.get("WUJI_ASSET_ROOT") or os.environ.get("ISAACLAB_ASSET_ROOT")
    if env_asset_root:
        candidates.append(Path(env_asset_root).expanduser())

    # Standard repo layout when both source/ and models/ live in the same tree.
    candidates.append(_TASK_DIR.parents[2] / "assets")
    # Common container layout in this project: mounted editable workspace.
    candidates.append(Path("/workspace/lkw_grasp/source/lkw_grasp/lkw_grasp/assets"))
    # Image-default workspace path.
    candidates.append(Path("/workspace/isaaclab"))

    seen: set[str] = set()
    for root in candidates:
        root_resolved = str(root)
        if root_resolved in seen:
            continue
        seen.add(root_resolved)
        usd_path = root / rel_path
        if usd_path.is_file():
            return str(usd_path)

    # Fall back to the standard in-repo path so any failure message stays concrete.
    return str(_TASK_DIR.parents[2] / "assets" / rel_path)


_USD_PATH = _resolve_nongfu_usd_path()

# ---------------------------------------------------------------------------
# RigidBody 物理属性（保守值，适合轻量瓶体）
# ---------------------------------------------------------------------------
_RIGID_PROPS = sim_utils.RigidBodyPropertiesCfg(
    kinematic_enabled=False,
    disable_gravity=False,
    enable_gyroscopic_forces=True,
    solver_position_iteration_count=8,
    solver_velocity_iteration_count=2,
    sleep_threshold=0.005,
    stabilization_threshold=0.0025,
    max_depenetration_velocity=1.0,
    max_contact_impulse=5,
)

# ---------------------------------------------------------------------------
# 坐标计算
# ---------------------------------------------------------------------------
# 先验使用“瓶底中心轴线帧”：
#   x,z 取截面中心；y 取瓶底起点。该帧相对 raw STL 原点的偏移如下。
_GRASP_FRAME_POS_OFFSET = (
    0.030945065915584564,
    0.0008377841711044311,
    0.031115681171417237,
)

# 旋转四元数：+90° 绕 X 轴 → (w, x, y, z) = (√2/2, √2/2, 0, 0)
_OBJ_ROT = (0.7071, 0.7071, 0.0, 0.0)

# 希望瓶底中心落在桌面参考点 (0.0, -0.17, 0.52)。由于 asset root 不是瓶底中心，
# 需要把 raw root 位置反向平移一个“旋转后的偏移量”。
_BOTTLE_BOTTOM_CENTER_POS = (0.0, -0.17, 0.52)
_ROTATED_GRASP_FRAME_OFFSET = (
    _GRASP_FRAME_POS_OFFSET[0],
    -_GRASP_FRAME_POS_OFFSET[2],
    _GRASP_FRAME_POS_OFFSET[1],
)
_OBJ_POS = (
    _BOTTLE_BOTTOM_CENTER_POS[0] - _ROTATED_GRASP_FRAME_OFFSET[0],
    _BOTTLE_BOTTOM_CENTER_POS[1] - _ROTATED_GRASP_FRAME_OFFSET[1],
    _BOTTLE_BOTTOM_CENTER_POS[2] - _ROTATED_GRASP_FRAME_OFFSET[2],
)

# rank01 prior 的世界系掌心目标约为 (-0.003, -0.142, 0.597)，
# 这里将 reset 放在其外侧/上方一些，避免直接穿模，同时明显偏向侧抓而非下压。
_HAND_RESET_POS = (0.06, -0.22, 0.68)
_HAND_RESET_QUAT = (
    0.33843748551988156,
    0.9266486429119616,
    0.01691269153197572,
    -0.16277690821963695,
)
_HAND_RESET_POS_NOISE = (0.010, 0.010, 0.012)
_HAND_RESET_ROT_NOISE = (0.020, 0.030, 0.020)

# ---------------------------------------------------------------------------
# 农夫山泉瓶配置
# ---------------------------------------------------------------------------
NONGFU_BOTTLE_CFG = GraspObjectCfg(
    name="nongfu_bottle",
    object_cfg=RigidObjectCfg(
        prim_path="/World/envs/env_.*/object_0",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_USD_PATH,
            rigid_props=_RIGID_PROPS,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=_OBJ_POS,
            rot=_OBJ_ROT,
        ),
    ),
    # env._reset_idx 使用 object_table_pos/rot 而非 init_state —— 必须显式指定。
    # 这里填的是 raw asset root 位置，不是瓶底中心位置。
    object_table_pos=_OBJ_POS,
    object_table_rot=_OBJ_ROT,  # +90° 绕 X 轴：Y→Z，使瓶子直立
    # ranked prior 格式：
    #   nongfu_bottle_rankXX_e{energy}.pt
    # 文件内 q 的布局仍是 xyz(3) | rot6d(6) | joints(20)，只是每文件已经是
    # 一条筛好的最优抓取，不再是 tra-*.pt 粒子集合。
    # 坐标系：GenDexGrasp 物体坐标系（Y 轴为高度，原点在瓶底中心轴线）；
    # env 通过 grasp_frame_pos/quat_offset 把 raw asset 局部帧对齐到该先验帧。
    grasp_frame_pos_offset=_GRASP_FRAME_POS_OFFSET,
    grasp_frame_quat_offset=(1.0, 0.0, 0.0, 0.0),
    prior_rot6d_mode="gram_schmidt",
    ranked_prior_dir=_PRIOR_DIR,
    ranked_prior_object_name="nongfu_bottle",
    prior_top_k=0,  # 默认使用目录内全部手势；需要课程学习时可改成 1/3/5...
    hand_reset_pos=_HAND_RESET_POS,
    hand_reset_quat=_HAND_RESET_QUAT,
    hand_reset_pos_noise=_HAND_RESET_POS_NOISE,
    hand_reset_rot_noise=_HAND_RESET_ROT_NOISE,
)
