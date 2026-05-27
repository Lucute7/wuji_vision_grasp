# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""GraspObjectCfg: 单个抓取物体的全量配置容器。

设计目标
--------
* 把"物体几何 + 先验数据目录 + 手型复位姿态"聚合在一起，避免把物体相关
  参数散落在 env_cfg.py / env.py 里。
* 支持同一个物体对应多条手势先验，训练 reset 时从先验池采样。
"""

from __future__ import annotations

from dataclasses import dataclass

from isaaclab.assets import RigidObjectCfg


@dataclass
class GraspObjectCfg:
    """单个可抓取物体的全量配置。

    Attributes
    ----------
    name:
        物体的可读名称，用于日志和调试。
    object_cfg:
        IsaacLab ``RigidObjectCfg``，描述物体的几何、物理材质、初始位置等。
        prim_path 中的 ``env_.*`` 部分将被 env 动态替换。
    ranked_prior_dir:
        每个 ``.pt`` 文件一条抓取姿态的先验目录。文件名可使用
        ``{object_name}_rankXX_e{energy}.pt`` 格式；加载时按 energy 排序，
        reset 时随机采样一条。
    q_tra_prior_dirs:
        兼容旧 GenDexGrasp ``tra-*.pt`` 粒子轨迹格式的目录列表。
    prior_top_k:
        合并排序后保留 energy 最低的前 k 个先验；0 表示保留全部。
    object_table_pos:
        物体在桌面的初始位置 (x, y, z) —— 局部坐标系（env origin 下）。
    object_table_rot:
        物体初始朝向四元数 (w, x, y, z)。
    hand_reset_pos:
        手掌复位时的局部中心位置 (x, y, z)，针对不同物体尺寸/位置微调。
    hand_reset_quat:
        手掌复位时的初始朝向四元数 (w, x, y, z)。
    hand_reset_pos_noise:
        手掌复位位置扰动幅度 (dx, dy, dz) in metres。
    hand_reset_rot_noise:
        手掌复位姿态的 Euler 扰动幅度 (droll, dpitch, dyaw)，单位 rad。
        若为 ``None``，则沿用 env 级通用默认值。
    reset_on_object_topple:
        物体倾倒超过阈值时是否终止并 reset；高瘦物体建议开启。
    object_topple_axis:
        物体局部坐标中用于判断“竖直方向”的轴。
    object_topple_max_angle:
        当前竖直轴相对 reset 竖直轴的最大允许夹角，单位 rad。
    hand_workspace_lower:
        手掌在局部坐标系下的运动下限 (x, y, z)。
    hand_workspace_upper:
        手掌在局部坐标系下的运动上限 (x, y, z)。
    grasp_frame_pos_offset:
        从资产 root/raw mesh 局部帧到“抓取先验帧”的平移偏移，单位 m，表达在
        物体局部坐标系中。env 会用它把当前手掌位置从资产局部帧换到先验帧。
        对于 asset root 已与先验帧一致的物体，保持 (0, 0, 0)。
    grasp_frame_quat_offset:
        抓取先验帧相对资产局部帧的旋转四元数 (w, x, y, z)。env 会同时用它
        对齐 current_palm_pos/current_palm_rot 和 .pt target_* 的 obs 格式。
    prior_rot6d_mode:
        .pt 中 q[3:9] 的 rot6d 解码方式。默认 ``gram_schmidt`` 对齐当前 q 文件
        约定；旧数据可设为 ``gendex_robust``。
    """

    # ------------------------------------------------------------------ #
    # 必填字段
    # ------------------------------------------------------------------ #
    name: str
    """物体可读名称，用于日志输出。"""

    object_cfg: RigidObjectCfg
    """IsaacLab RigidObject 配置（几何 + 物理 + 初始状态）。"""

    # ------------------------------------------------------------------ #
    # 先验数据
    # ------------------------------------------------------------------ #
    ranked_prior_dir: str | None = None
    """每个 .pt 文件一条 q[29] 抓取姿态的目录；用于同物体多手势训练。"""

    ranked_prior_object_name: str = ""
    """ranked_prior_dir 内的文件名前缀；为空时使用 name。"""

    q_tra_prior_dirs: list[str] | None = None
    """兼容旧 GenDexGrasp tra-*.pt 粒子轨迹格式的目录列表。"""

    prior_top_k: int = 0
    """保留 energy 最低的 top-k 个先验，0 = 保留全部。"""

    # ------------------------------------------------------------------ #
    # 物体初始位置（局部坐标系）
    # ------------------------------------------------------------------ #
    object_table_pos: tuple[float, float, float] = (0.0, -0.17, 0.56)
    """物体在桌面中心的局部初始位置 (x, y, z)。"""

    object_table_rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """物体初始朝向四元数 (w, x, y, z)。球体可保持单位四元数。"""

    grasp_frame_pos_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """资产局部帧 -> 抓取先验帧的平移偏移 (dx, dy, dz)，单位 m。"""

    grasp_frame_quat_offset: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """抓取先验帧在资产局部帧中的朝向四元数 (w, x, y, z)。"""

    prior_rot6d_mode: str = "gram_schmidt"
    """q[3:9] 的 rot6d 解码方式：``gram_schmidt`` 或 ``gendex_robust``。"""

    hand_frame_pos_correction: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """先验手根帧到 IsaacLab 掌根帧的固定平移，表达在先验手根局部帧中。"""

    hand_frame_quat_correction: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """先验手根帧到 IsaacLab 掌根帧的固定旋转四元数，后乘到 q[3:9] 解码结果。"""

    # ------------------------------------------------------------------ #
    # 手掌复位参数（针对该物体几何位置微调）
    # ------------------------------------------------------------------ #
    hand_reset_pos: tuple[float, float, float] = (0.22, -0.30, 0.72)
    """手掌复位时在局部坐标系中的中心位置 (x, y, z)。

    默认在物体 +x 侧斜上方（非正上方），使手从较远处斜向靠近侧抓先验，
    避免复位后立即出现向下压的动作。
    """

    hand_reset_quat: tuple[float, float, float, float] = (0.0, 0.0, -0.7071, 0.7071)
    """手掌复位时的初始朝向四元数 (w, x, y, z)。"""

    hand_reset_pos_noise: tuple[float, float, float] = (0.015, 0.012, 0.015)
    """复位时手掌位置扰动幅度（各轴独立），单位 m。"""

    hand_reset_rot_noise: tuple[float, float, float] | None = None
    """复位时手掌姿态扰动幅度（Euler XYZ），单位 rad；None 表示沿用 env 默认值。"""

    reset_on_object_topple: bool = False
    """物体倾倒超过阈值时是否终止 episode。"""

    object_topple_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    """物体局部坐标中代表“竖直”的轴，用于倾倒检测。"""

    object_topple_max_angle: float = 1.0471975511965976
    """允许物体竖直轴偏离初始竖直轴的最大角度，默认 60 度。"""

    hand_workspace_lower: tuple[float, float, float] = (-0.28, -0.45, 0.52)
    """手掌局部坐标下的运动下界 (x, y, z)。"""

    hand_workspace_upper: tuple[float, float, float] = (0.28, 0.12, 0.90)
    """手掌局部坐标下的运动上界 (x, y, z)。"""
