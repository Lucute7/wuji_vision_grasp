# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""WujiVisualGraspEnvCfg: 单物体多手势抓取任务的基础配置类。

设计原则
--------
* 本文件只包含"物体无关"的通用参数：机器人、仿真、奖励、调试开关等。
* 物体相关配置（几何、先验目录、手型复位姿态）通过 ``OBJECT_CFG`` 注入。
* 同一物体可在 prior 目录内放多条手势，reset 时从该 prior 池中随机采样。

切换训练内容
--------
**只需编辑 train_config.py**，无需修改本文件或 env.py。

  ``OBJECT_CFG = NONGFU_BOTTLE_CFG``
"""

from __future__ import annotations

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass

from .objects import GraspObjectCfg
from . import train_config


_PACKAGE_ROOT = Path(__file__).resolve().parents[3]
WUJI_ASSETS_DIR = Path(os.environ.get("WUJI_ASSET_ROOT", _PACKAGE_ROOT / "assets"))
HAND_ONLY_USD_PATH = str(WUJI_ASSETS_DIR / "models" / "usd_floating_hand" / "hand_asset.usd")


@configclass
class WujiVisualGraspEnvCfg(DirectRLEnvCfg):
    # ------------------------------------------------------------------ #
    # 基本 env 参数
    # ------------------------------------------------------------------ #
    decimation = 4
    episode_length_s = 10.0

    # action 布局: palm_delta(6) dx,dy,dz,droll,dpitch,dyaw + finger_targets(20)
    action_space = 26

    # obs 布局 (共 194 维):
    #   hand_qpos(20) + hand_qvel(20) + current_palm_pos_obj(3) + current_palm_rot_obj(4)
    #   + fingertip_pos(15) + fingertip_vel(30) + prev_action(26)
    #   + fingertip_contact_magnitude(5)
    #   + object_pos(3) + object_rot(4) + object_linvel(3) + object_angvel(3)
    #   + object_height(1) + object_rel_palm_pos(3)
    #   + target_qpos(20) + delta_qpos(20)
    #   + target_palm_pos_obj(3) + target_palm_rot_obj(4)
    #   + delta_palm_pos_obj(3) + delta_palm_rot_obj(4)
    # NOTE: current_palm_pos_obj / current_palm_rot_obj 使用“抓取先验帧”表达：
    # 对多数物体它与 asset local frame 相同；特殊物体可通过 per-object 的平移
    # 和旋转 offset 把 asset frame 对齐到 .pt 里的 q[0:9] frame。
    # 与 .pt 先验的 q[0:3]/q[3:9] 使用同一参照系，policy 无需内部做坐标变换。
    # 部署时先转到 asset frame，再用 grasp_frame_pos/quat_offset 转到 prior frame。
    _OBS_BASE = 194
    observation_space = _OBS_BASE

    state_space = 0
    asymmetric_obs = False
    # ------------------------------------------------------------------ #
    # 视觉特征（可选）
    # ------------------------------------------------------------------ #
    use_visual_features = False
    visual_feat_dim = 64

    # ------------------------------------------------------------------ #
    # 目标来源
    #   "prior_pt" – 从当前物体配置的 prior 目录加载 .pt 先验
    #   "dummy"    – 使用下方 dummy_* 手工先验（开发调试用）
    #   "external" – 运行时由外部调用 set_target_grasp() 注入
    # ------------------------------------------------------------------ #
    target_source: str = "prior_pt"

    # ------------------------------------------------------------------ #
    # ★ 单物体配置
    # ------------------------------------------------------------------ #
    OBJECT_CFG: GraspObjectCfg = None  # type: ignore[assignment]

    def __post_init__(self):
        super().__post_init__()
        if self.OBJECT_CFG is None:
            self.OBJECT_CFG = train_config.OBJECT_CFG
        print(
            "[WujiVisualGraspEnvCfg] Loaded OBJECT_CFG from "
            f"{getattr(train_config, '__file__', '<unknown>')}: {self.OBJECT_CFG.name}"
        )
        self.observation_space = self._OBS_BASE

        if self.debug_no_object:
            # 用一个 kinematic 鬼影小球替换真实物体资产：
            # * kinematic_enabled=True → 不参与物理计算，不阻挡手
            # * collision_enabled=False → 完全无碰撞体积
            # * 位置取 OBJECT_CFG.object_table_pos，保持坐标系变换正常
            _ghost_cfg = sim_utils.SphereCfg(
                radius=0.001,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True,
                    disable_gravity=True,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=False,
                ),
                visual_material=None,
            )
            self.object_cfg = RigidObjectCfg(
                prim_path="/World/envs/env_.*/object",
                spawn=_ghost_cfg,
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=self.OBJECT_CFG.object_table_pos,
                    rot=(1.0, 0.0, 0.0, 0.0),
                ),
            )
            self.scene.replicate_physics = True
        else:
            self.object_cfg = self.OBJECT_CFG.object_cfg.replace(
                prim_path="/World/envs/env_.*/object",
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=self.OBJECT_CFG.object_table_pos,
                    rot=self.OBJECT_CFG.object_table_rot,
                ),
            )
            self.scene.replicate_physics = True
    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        physx=PhysxCfg(
            bounce_threshold_velocity=0.2,
            max_position_iteration_count=8,
            max_velocity_iteration_count=4,
            solve_articulation_contact_last=True,
        ),
    )
    # robot
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=HAND_ONLY_USD_PATH,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=False,
                enable_gyroscopic_forces=False,
                angular_damping=0.01,
                max_linear_velocity=80.0,
                max_angular_velocity=80.0,
                max_depenetration_velocity=0.18,   # limit penetration correction speed for lightweight links
                max_contact_impulse=25.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
                sleep_threshold=0.005,
                stabilization_threshold=0.0005,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.22, -0.30, 1.20),  # spawn well above table; _reset_idx moves it immediately
            joint_pos={".*": 0.0},
        ),
        actuators={
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                effort_limit_sim=0.25,
                stiffness=2.0,
                damping=0.35,
                friction=0.01,
            ),
        },
        soft_joint_pos_limit_factor=1.0,
    )

    actuated_joint_names = [
        "right_hand_thumbMP_joint",
        "right_hand_thumbMIP_joint",
        "right_hand_thumbIP_joint",
        "right_hand_thumbDIP_joint",
        "right_hand_indexMP_joint",
        "right_hand_indexMIP_joint",
        "right_hand_indexPIP_joint",
        "right_hand_indexDIP_joint",
        "right_hand_middleMP_joint",
        "right_hand_middleMIP_joint",
        "right_hand_middlePIP_joint",
        "right_hand_middleDIP_joint",
        "right_hand_ringMP_joint",
        "right_hand_ringMIP_joint",
        "right_hand_ringPIP_joint",
        "right_hand_ringDIP_joint",
        "right_hand_pinkyMP_joint",
        "right_hand_pinkyMIP_joint",
        "right_hand_pinkyPIP_joint",
        "right_hand_pinkyDIP_joint",
    ]
    fingertip_body_names = [
        "right_hand_thumbDIP_link",
        "right_hand_indexDIP_link",
        "right_hand_middleDIP_link",
        "right_hand_ringDIP_link",
        "right_hand_pinkyDIP_link",
    ]
    # palm (hand center) body for pose tracking
    palm_body_name = "right_hand_body_link"

    # ------------------------------------------------------------------ #
    # 桌面（所有物体共用同一张桌子）
    # ------------------------------------------------------------------ #
    table_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/table",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.6, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.55)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -0.17, 0.50), rot=(1.0, 0.0, 0.0, 0.0)),
    )
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=8192, env_spacing=0.75, replicate_physics=True, clone_in_fabric=False
    )
    # reset

    # ------------------------------------------------------------------ #
    # 手掌复位参数（通用默认值；多物体时由各 GraspObjectCfg 覆盖，
    # 每次 reset 根据当前 env 分配到的物体动态选取对应值）
    # ------------------------------------------------------------------ #
    # 手在物体 +x 侧斜上方开始（避免从正上方直接下压）
    # 物体在 (0, -0.17, ~0.58)，复位位置在 (+0.22, -0.30, 0.72)，
    # 斜向靠近侧抓先验目标而非从正上方下压。
    hand_reset_pos = (0.22, -0.30, 0.72)
    hand_reset_pos_noise = (0.015, 0.012, 0.015)
    hand_reset_quat = (0, 0, -0.7071, 0.7071)
    # moderate tilt jitter to encourage diverse approach angles
    hand_reset_rot_noise = (0.06, 0.08, 0.04)
    use_target_relative_reset = True
    target_relative_reset_lateral_offset = 0.06
    target_relative_reset_vertical_offset = 0.02
    palm_action_translation_scale = 0.009
    palm_action_rotation_scale = 0.030
    root_vel_lpf_alpha = 0.10
    max_root_lin_vel = 0.14
    max_root_ang_vel = 0.75
    # Slew-rate limit for finger joint position targets (rad / env-step).
    max_dof_target_delta = 0.014
    pinky_dof_target_delta_scale = 0.45
    fingertip_contact_obs_clip = 5.0
    fingertip_contact_obs_scale = 0.1
    action_ramp_steps = 30
    action_ramp_min_scale = 0.20
    hand_workspace_lower = (-0.28, -0.45, 0.52)
    hand_workspace_upper = (0.28, 0.12, 0.90)
    # dummy vision targets (used when target_source == "dummy")
    # side-grasp prior in object frame, following Side_Grasp_Prior_Template.md
    dummy_qpos_noise_scale = 0.02
    # Align the prior with the current reset pose: hand starts on the object's +x side.
    dummy_palm_pos_obj_offset = (0.00, -0.11, 0.05)
    dummy_palm_pos_obj_noise = (0.008, 0.006, 0.008)
    dummy_palm_rot_obj_noise = (0.03, 0.03, 0.05)
    dummy_palm_rot_obj_rpy = (-1.57, 0.00, 3.1416)
    # Current Wuji joint order is thumb, index, middle, ring, pinky.
    dummy_qpos_prior = (
        -0.12, 0.95, 0.30, 0.50,   # thumb
        0.05, 0.45, 0.95, 0.65,   # index
        -0.02, 0.40, 0.85, 0.60,   # middle
        -0.02, 0.40, 0.85, 0.60,   # ring
        0.05, 0.60, 1.00, 0.80,   # pinky
    )
    # ------------------------------------------------------------------ #
    # Prior-guided lift-only reward (strictly following design doc)
    # ------------------------------------------------------------------ #
    # align reward: linear -0.5 * (w_pos*pos_err + w_rot*rot_err + w_qpos*qpos_err)
    w_align_pos = 0.60
    w_align_rot = 0.1
    w_align_qpos = 0.60
    # align gate (strict set)
    align_hand_pos_thresh = 0.09
    align_hand_rot_thresh = 0.50
    # qpos threshold uses mean absolute joint error (rad per joint), not summed L1.
    align_qpos_thresh = 0.4
    align_right_hand_dist_thresh = 0.08
    align_tip_sum_dist_thresh = 0.90

    # reach reward (target-conditioned: palm uses delta_palm_pos to target palm in object frame)
    w_reach_palm = 0.06
    w_reach_tip_sum = 0.05


    # contact sensing (used by diagnostics)
    thumb_contact_force_thresh = 0.15
    # fingertip must be close to object center to count as object contact (anti self-contact exploit)
    contact_object_dist_thresh = 0.06

    # ------------------------------------------------------------------ #
    # lift and hold
    # A valid lift must clear this height and keep the object upright; this avoids
    # treating topple/bounce root motion as a successful off-ground lift.
    lift_height_thresh = 0.02
    # goal-distance bonus: bonus(d)=1/(1+goal_bonus_dist_scale*d), d<=goal_bonus_max_dist, else 0
    goal_bonus_max_dist = 0.05
    goal_bonus_dist_scale = 10.0
    # goal-lift shaping: goal position = object_init_pos + (0, 0, goal_lift_height_offset)
    goal_lift_height_offset = 0.2
    goal_lift_bias = 0.9
    goal_lift_dist_scale = 2.0
    # hand-up shaping (active when align flag >= 2)
    hand_up_stage1_height_thresh = 0.001
    hand_up_stage2_height_thresh = 0.2
    hand_up_stage1_base = 0.1
    hand_up_stage1_action_scale = 0.1
    hand_up_stage2_reward = 0.2
    # stage2: reward = hand_up_stage2_reward - hand_up_stage2_dist_scale * goal_dist
    # penalizes the hand drifting away from the goal target
    hand_up_stage2_dist_scale: float = 0.1
    hold_reward_scale = 0.5
    hold_lift_thresh = 0.15
    hold_linvel_thresh = 0.10
    hold_angvel_thresh = 1.00

    # penalties
    action_penalty_scale = 0.001
    pre_lift_topple_penalty_scale = 10.0
    pre_lift_upright_penalty_scale = 0.4
    # success-gated velocity penalty: no penalty within tolerance, linear penalty beyond.
    # scale=0.1 keeps peak penalty (~0.05-0.25) at ~5-20% of positive success reward (~1.4),
    # strong enough to incentivize stillness without dominating or reversing the success signal.
    success_vel_penalty_scale: float = 0.1
    success_linvel_tol: float = 0.1   # m/s  (matches hold_linvel_thresh)
    success_angvel_tol: float = 1.0   # rad/s (matches hold_angvel_thresh)

    # success (lift-only)
    success_lift_thresh = 0.2
    success_hold_steps = 10
    # env termination helper
    fall_dist = 0.24
    terminate_on_success = False
    vel_obs_scale = 0.2
    av_factor = 0.1
    act_moving_average = 0.35
    invalid_joint_vel_warmup_steps = 0  # debug mode: expose joint-velocity resets immediately
    # invalid-state guards (anti-explosion)
    state_pos_abs_limit = 5.0
    state_linvel_abs_limit = 50.0
    state_angvel_abs_limit = 100.0
    joint_pos_abs_limit = 6.0
    joint_vel_abs_limit = 100.0  # tightened from 500: detect explosion faster
    quat_norm_min = 0.25
    quat_norm_max = 2.0
    enable_reset_health_check = True
    reset_health_max_retries = 1
    # ── 调试开关：True = 训练时完全锁住 root（只动 fingers），用于实验隔离 Root 耦合影响
    debug_lock_root: bool = False
    # ── 调试开关：True = 强制所有 action 为零（policy 不介入），用于测试 reset 姿态/自碰撞/物理配置本身是否稳定
    debug_zero_action: bool = False
    # ── 调试开关：True = 忽略 policy 的手指 action，将所有手指关节固定在 dummy_qpos_prior
    #   配合 debug_lock_root=True 使用，排查关节源头问题（先验姿态是否超限或不合法）
    debug_fixed_finger_targets: bool = False
    # ── 调试开关：True = 用无碰撞鬼影小球替换真实物体资产，手不被物体阻挡
    #   obs 停用 object_height/linvel/angvel（均为零），先验坐标系变换仍然正常工作
    debug_no_object: bool = False
