# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import (
    axis_angle_from_quat,
    quat_apply,
    quat_conjugate,
    quat_from_euler_xyz,
    quat_mul,
    sample_uniform,
    saturate,
)

if TYPE_CHECKING:
    from .wuji_visual_grasp_env_cfg import WujiVisualGraspEnvCfg


class WujiVisualGraspEnv(DirectRLEnv):
    cfg: WujiVisualGraspEnvCfg

    def __init__(self, cfg: WujiVisualGraspEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.num_hand_dofs = self.hand.num_joints

        # buffers for position targets
        self.prev_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)
        self.cur_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)
        self.actions = torch.zeros((self.num_envs, self.cfg.action_space), dtype=torch.float, device=self.device)
        self.palm_actions = torch.zeros((self.num_envs, 6), dtype=torch.float, device=self.device)
        self.finger_actions = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)

        # list of actuated joints
        self.actuated_dof_indices = list()
        for joint_name in cfg.actuated_joint_names:
            self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))

        # finger bodies
        self.finger_bodies = list()
        for body_name in self.cfg.fingertip_body_names:
            self.finger_bodies.append(self.hand.body_names.index(body_name))
        self.finger_bodies.sort()
        self.num_fingertips = len(self.finger_bodies)

        # palm (hand center) body index for pose tracking
        self.palm_body_idx = self.hand.body_names.index(self.cfg.palm_body_name)

        # joint limits
        joint_pos_limits = self.hand.root_physx_view.get_dof_limits().to(self.device)
        self.hand_dof_lower_limits = joint_pos_limits[..., 0]
        self.hand_dof_upper_limits = joint_pos_limits[..., 1]

        # track goal resets
        self.reset_goal_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.pregrasp_reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Grasp target buffers written by the visual module at reset.
        self.target_qpos = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float, device=self.device)
        # Target palm pose is defined in the object frame.
        self.target_palm_pos = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.target_palm_rot = torch.zeros((self.num_envs, 4), dtype=torch.float, device=self.device)
        self.target_palm_rot[:, 0] = 1.0

        self.visual_feat_buf = torch.zeros(
            (self.num_envs, self.cfg.visual_feat_dim), dtype=torch.float, device=self.device
        )

        obj_cfg = self.cfg.OBJECT_CFG
        _obj_table_pos = torch.tensor(
            obj_cfg.object_table_pos, dtype=torch.float, device=self.device
        ).repeat(self.num_envs, 1)
        self.object_init_pos = _obj_table_pos.clone()
        self.object_init_z = (_obj_table_pos[:, 2] + self.scene.env_origins[:, 2]).unsqueeze(-1)
        self.hand_default_root_state = self.hand.data.default_root_state.clone()
        self.grasp_frame_pos_offset = torch.tensor(
            obj_cfg.grasp_frame_pos_offset,
            dtype=torch.float,
            device=self.device,
        ).repeat(self.num_envs, 1)
        self.grasp_frame_quat_offset = self._safe_normalize_quat(
            torch.tensor(
                obj_cfg.grasp_frame_quat_offset,
                dtype=torch.float,
                device=self.device,
            ).repeat(self.num_envs, 1)
        )
        # object-centric tracking buffers
        self.object_height = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.object_rel_palm_pos = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        # 聚合缓冲（直接引用单个 RigidObject 数据）
        self.object_pos_w = self.object.data.root_pos_w.clone()
        self.object_rot_w = self.object.data.root_quat_w.clone()
        self.object_linvel_w = self.object.data.root_lin_vel_w.clone()
        self.object_angvel_w = self.object.data.root_ang_vel_w.clone()
        self.hand_workspace_lower = torch.tensor(
            obj_cfg.hand_workspace_lower,
            dtype=torch.float, device=self.device,
        ).repeat(self.num_envs, 1)
        self.hand_workspace_upper = torch.tensor(
            obj_cfg.hand_workspace_upper,
            dtype=torch.float, device=self.device,
        ).repeat(self.num_envs, 1)
        self.hand_root_pos_targets = self.hand.data.root_pos_w.clone()
        self.hand_root_rot_targets = self.hand.data.root_quat_w.clone()
        self.root_lin_vel_cmd_filt = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_ang_vel_cmd_filt = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.root_pos_err_norm = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.root_rot_err_norm = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.root_lin_vel_cmd_norm = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.root_lin_vel_actual_norm = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.action_ramp_scale = torch.ones((self.num_envs, 1), dtype=torch.float, device=self.device)
        self.dof_target_delta_scale = torch.ones(
            (1, len(self.cfg.actuated_joint_names)), dtype=torch.float, device=self.device
        )
        for joint_id, joint_name in enumerate(self.cfg.actuated_joint_names):
            if "pinky" in joint_name:
                self.dof_target_delta_scale[:, joint_id] = float(self.cfg.pinky_dof_target_delta_scale)
        self._fixed_base_checked = False
        self._is_fixed_base_cached = False

        # track successes
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.current_successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)
        self.success_hold_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        # 先验字典格式: {"joints": [N,20], "palm_pos": [N,3], "palm_quat": [N,4]}
        self._grasp_priors = None
        print(
            "[WujiVisualGraspEnv] Guards: "
            f"joint_vel_warmup={self.cfg.invalid_joint_vel_warmup_steps}, "
            f"joint_vel_abs_limit={self.cfg.joint_vel_abs_limit}, "
            f"w_align_rot={self.cfg.w_align_rot}"
        )
        rot_noise = obj_cfg.hand_reset_rot_noise if obj_cfg.hand_reset_rot_noise is not None else self.cfg.hand_reset_rot_noise
        print(
            f"[WujiVisualGraspEnv] Object '{obj_cfg.name}' "
            f"reset_pos={obj_cfg.hand_reset_pos} "
            f"reset_quat={obj_cfg.hand_reset_quat} "
            f"reset_rot_noise={rot_noise} "
            f"grasp_frame_offset={obj_cfg.grasp_frame_pos_offset} "
            f"grasp_frame_quat={obj_cfg.grasp_frame_quat_offset} "
            f"rot6d_mode={obj_cfg.prior_rot6d_mode}"
        )
        print(
            "[WujiVisualGraspEnv] Joint index map: "
            + ", ".join(f"{i}:{name}" for i, name in enumerate(self.cfg.actuated_joint_names))
        )
        if self.cfg.target_source == "prior_pt":
            from .prior_loader import load_gendex_priors, load_ranked_priors
            import warnings
            try:
                if obj_cfg.ranked_prior_dir:
                    object_name = obj_cfg.ranked_prior_object_name or obj_cfg.name
                    self._grasp_priors = load_ranked_priors(
                        obj_cfg.ranked_prior_dir,
                        object_name,
                        device=self.device,
                        top_k=obj_cfg.prior_top_k,
                        rot6d_mode=obj_cfg.prior_rot6d_mode,
                    )
                    print(
                        f"[WujiVisualGraspEnv] Object '{obj_cfg.name}': "
                        f"loaded {self._grasp_priors['joints'].shape[0]} ranked prior(s)"
                    )
                elif obj_cfg.q_tra_prior_dirs:
                    self._grasp_priors = load_gendex_priors(
                        obj_cfg.q_tra_prior_dirs,
                        device=self.device,
                        top_k=obj_cfg.prior_top_k,
                        rot6d_mode=obj_cfg.prior_rot6d_mode,
                    )
                    print(
                        f"[WujiVisualGraspEnv] Object '{obj_cfg.name}': "
                        f"loaded {self._grasp_priors['joints'].shape[0]} q_tra prior(s)"
                    )
                else:
                    warnings.warn(
                        f"[WujiVisualGraspEnv] Object '{obj_cfg.name}' has no prior directory; "
                        "falling back to dummy targets."
                    )
                if self._grasp_priors is not None:
                    pos_corr = torch.tensor(
                        getattr(obj_cfg, "hand_frame_pos_correction", (0.0, 0.0, 0.0)),
                        dtype=torch.float32,
                        device=self.device,
                    ).unsqueeze(0)
                    quat_corr = torch.tensor(
                        getattr(obj_cfg, "hand_frame_quat_correction", (1.0, 0.0, 0.0, 0.0)),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    quat_corr = quat_corr / quat_corr.norm().clamp(min=1.0e-8)
                    has_pos_corr = pos_corr.abs().max() > 1.0e-8
                    has_quat_corr = (
                        quat_corr - torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
                    ).abs().max() > 1.0e-5
                    if has_pos_corr:
                        base_quat = self._grasp_priors["palm_quat"]
                        self._grasp_priors["palm_pos"] = self._grasp_priors["palm_pos"] + quat_apply(
                            base_quat,
                            pos_corr.expand_as(self._grasp_priors["palm_pos"]),
                        )
                    if has_quat_corr:
                        self._grasp_priors["palm_quat"] = quat_mul(
                            self._grasp_priors["palm_quat"],
                            quat_corr.unsqueeze(0).expand_as(self._grasp_priors["palm_quat"]),
                        )
                    if has_pos_corr or has_quat_corr:
                        print(
                            f"[WujiVisualGraspEnv] Applied hand_frame correction "
                            f"pos={getattr(obj_cfg, 'hand_frame_pos_correction', (0.0, 0.0, 0.0))} "
                            f"quat={getattr(obj_cfg, 'hand_frame_quat_correction', (1.0, 0.0, 0.0, 0.0))} "
                            f"to {self._grasp_priors['palm_quat'].shape[0]} prior(s)."
                        )
            except FileNotFoundError as e:
                warnings.warn(
                    f"[WujiVisualGraspEnv] prior_pt mode requested for object "
                    f"'{obj_cfg.name}' but files not found ({e}); falling back to dummy targets."
                )
        else:
            self._grasp_priors = None


    def _setup_scene(self):
        # ── 机器人与桌子（所有物体共用） ──────────────────────────────────── #
        self.hand = Articulation(self.cfg.robot_cfg)
        self.table = RigidObject(self.cfg.table_cfg)

        self.object = RigidObject(self.cfg.object_cfg)

        # 添加地面
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        # 注册到 scene
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object
        self.scene.rigid_objects["table"] = self.table
        # 全局光照
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if self.cfg.debug_zero_action:
            actions = torch.zeros_like(actions)
        safe_actions = torch.nan_to_num(actions, nan=0.0, posinf=1.0, neginf=-1.0)
        self.actions = torch.clamp(safe_actions, -1.0, 1.0).clone()
        self.action_ramp_scale = self._compute_action_ramp_scale()
        self.palm_actions = self.actions[:, :6] * self.action_ramp_scale
        self.finger_actions = self.actions[:, 6:]

        # Update palm root targets once per environment step.
        delta_pos_local = self.palm_actions[:, :3] * self.cfg.palm_action_translation_scale
        hand_pos_local = self.hand_root_pos_targets - self.scene.env_origins
        hand_pos_local = hand_pos_local + delta_pos_local
        hand_pos_local = torch.clamp(hand_pos_local, min=self.hand_workspace_lower, max=self.hand_workspace_upper)
        self.hand_root_pos_targets = hand_pos_local + self.scene.env_origins
        self.hand_root_pos_targets = torch.nan_to_num(self.hand_root_pos_targets, nan=0.0, posinf=0.0, neginf=0.0)

        delta_euler = self.palm_actions[:, 3:6] * self.cfg.palm_action_rotation_scale
        delta_quat = quat_from_euler_xyz(delta_euler[:, 0], delta_euler[:, 1], delta_euler[:, 2])
        self.hand_root_rot_targets = quat_mul(delta_quat, self.hand_root_rot_targets)
        self.hand_root_rot_targets = self._safe_normalize_quat(self.hand_root_rot_targets)

    def _apply_action(self) -> None:
        if not self._fixed_base_checked:
            self._fixed_base_checked = True
            self._is_fixed_base_cached = bool(self.hand.is_fixed_base)

        # True freeze test: zero root velocity + hold current joint positions.
        # Bypasses all target tracking. If the sim explodes here, the root cause
        # is in the reset pose / self-collision geometry, NOT in action/target logic.
        if self.cfg.debug_zero_action:
            zero_vel = torch.zeros((self.num_envs, 6), dtype=torch.float, device=self.device)
            self.hand.write_root_velocity_to_sim(zero_vel)
            current_dof_pos = self.hand.data.joint_pos
            self.cur_targets[:, self.actuated_dof_indices] = current_dof_pos[:, self.actuated_dof_indices]
            self.prev_targets[:, self.actuated_dof_indices] = current_dof_pos[:, self.actuated_dof_indices]
            self.hand.set_joint_position_target(
                current_dof_pos[:, self.actuated_dof_indices], joint_ids=self.actuated_dof_indices
            )
            # Keep root targets in sync so there's no error accumulation.
            self.hand_root_pos_targets = self.hand.data.root_pos_w.clone()
            self.hand_root_rot_targets = self.hand.data.root_quat_w.clone()
            return

        current_root_pos = self.hand.data.root_pos_w
        current_root_rot = self.hand.data.root_quat_w
        pos_error = self.hand_root_pos_targets - current_root_pos
        rot_error = axis_angle_from_quat(quat_mul(self.hand_root_rot_targets, quat_conjugate(current_root_rot)))

        # 用 physics_dt（单个 physics step 时长）而非 step_dt（env-step），
        # 因为 _apply_action 在每个 physics step 都被调用（decimation 次），
        # 用 step_dt 会把速度放大 decimation 倍（4×）注入 PhysX。
        root_lin_vel_des = pos_error / self.physics_dt
        root_ang_vel_des = rot_error / self.physics_dt

        # First-order filtering for smoother palm tracking commands.
        alpha = self.cfg.root_vel_lpf_alpha
        self.root_lin_vel_cmd_filt = alpha * root_lin_vel_des + (1.0 - alpha) * self.root_lin_vel_cmd_filt
        self.root_ang_vel_cmd_filt = alpha * root_ang_vel_des + (1.0 - alpha) * self.root_ang_vel_cmd_filt

        root_lin_vel_cmd = torch.clamp(
            self.root_lin_vel_cmd_filt,
            min=-self.cfg.max_root_lin_vel,
            max=self.cfg.max_root_lin_vel,
        )
        root_ang_vel_cmd = torch.clamp(
            self.root_ang_vel_cmd_filt,
            min=-self.cfg.max_root_ang_vel,
            max=self.cfg.max_root_ang_vel,
        )
        self.root_pos_err_norm = torch.norm(pos_error, p=2, dim=-1)
        self.root_rot_err_norm = torch.norm(rot_error, p=2, dim=-1)
        self.root_lin_vel_cmd_norm = torch.norm(root_lin_vel_cmd, p=2, dim=-1)
        self.root_lin_vel_actual_norm = torch.norm(self.hand.data.root_lin_vel_w, p=2, dim=-1)
        # debug_lock_root: 锁住 root，只用于隔离实验，正常训练应关闭此选项。
        if self.cfg.debug_lock_root:
            root_vel_to_write = torch.zeros_like(torch.cat((root_lin_vel_cmd, root_ang_vel_cmd), dim=-1))
        else:
            root_vel_to_write = torch.cat((root_lin_vel_cmd, root_ang_vel_cmd), dim=-1)
        self.hand.write_root_velocity_to_sim(root_vel_to_write)

        lower = self.hand_dof_lower_limits[:, self.actuated_dof_indices]
        upper = self.hand_dof_upper_limits[:, self.actuated_dof_indices]
        desired_targets = scale(self.finger_actions, lower, upper)
        # debug_fixed_finger_targets uses the same slew-rate limiter instead of
        # teleporting joint targets, otherwise the diagnostic itself can create spikes.
        if self.cfg.debug_fixed_finger_targets:
            fixed = torch.tensor(
                self.cfg.dummy_qpos_prior, dtype=torch.float, device=self.device
            ).unsqueeze(0).expand(self.num_envs, -1)
            desired_targets = torch.clamp(fixed, min=lower, max=upper)

        self.cur_targets[:, self.actuated_dof_indices] = desired_targets
        self.cur_targets[:, self.actuated_dof_indices] = (
            self.cfg.act_moving_average * self.cur_targets[:, self.actuated_dof_indices]
            + (1.0 - self.cfg.act_moving_average) * self.prev_targets[:, self.actuated_dof_indices]
        )

        # Limit per-step target jumps to avoid large impulsive joint velocity spikes.
        target_delta = self.cur_targets[:, self.actuated_dof_indices] - self.prev_targets[:, self.actuated_dof_indices]
        target_delta_limit = self.cfg.max_dof_target_delta * self.action_ramp_scale * self.dof_target_delta_scale
        target_delta = torch.clamp(
            target_delta,
            min=-target_delta_limit,
            max=target_delta_limit,
        )
        self.cur_targets[:, self.actuated_dof_indices] = self.prev_targets[:, self.actuated_dof_indices] + target_delta

        self.cur_targets[:, self.actuated_dof_indices] = saturate(
            self.cur_targets[:, self.actuated_dof_indices],
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )

        self.prev_targets[:, self.actuated_dof_indices] = self.cur_targets[:, self.actuated_dof_indices]

        self.hand.set_joint_position_target(
            self.cur_targets[:, self.actuated_dof_indices], joint_ids=self.actuated_dof_indices
        )

    def _compute_action_ramp_scale(self) -> torch.Tensor:
        ramp_steps = max(int(self.cfg.action_ramp_steps), 0)
        if ramp_steps <= 0:
            return torch.ones((self.num_envs, 1), dtype=torch.float, device=self.device)
        progress = (self.episode_length_buf.float() + 1.0) / float(ramp_steps)
        progress = torch.clamp(progress, min=0.0, max=1.0).unsqueeze(-1)
        min_scale = float(max(0.0, min(1.0, self.cfg.action_ramp_min_scale)))
        return min_scale + (1.0 - min_scale) * progress

    def _get_observations(self) -> dict:
        if self.cfg.asymmetric_obs:
            self.fingertip_force_sensors = self.hand.root_physx_view.get_link_incoming_joint_force()[
                :, self.finger_bodies
            ]

        # Only "full" obs type is supported for the grasp task.
        obs = self.compute_full_observations()
        obs, obs_invalid = self._sanitize_tensor(obs, clip_value=1.0e3)

        if self.cfg.asymmetric_obs:
            states = self.compute_full_state()
            states, states_invalid = self._sanitize_tensor(states, clip_value=1.0e3)
        else:
            states_invalid = torch.tensor(0, device=self.device)

        observations = {"policy": obs}
        if self.cfg.asymmetric_obs:
            observations = {"policy": obs, "critic": states}

        if "log" not in self.extras:
            self.extras["log"] = dict()
        self.extras["log"]["obs_invalid_count"] = obs_invalid.float()
        if self.cfg.asymmetric_obs:
            self.extras["log"]["states_invalid_count"] = states_invalid.float()
        return observations

    def _get_rewards(self) -> torch.Tensor:
        self._compute_intermediate_values()
        self._update_pregrasp_latch()
        object_not_toppled, object_up_dot = self._compute_object_upright_mask()

        (
            total_reward,
            self.success_hold_steps[:],
            self.successes[:],
            align_reward,
            reach_reward,
            lift_reward,
            goal_hand_rew,
            goal_bonus,
            hand_up_reward,
            pre_lift_upright_penalty,
            pre_lift_topple_penalty,
            vel_penalty,
        ) = compute_grasp_reward(
            self.success_hold_steps,
            self.successes,
            self.delta_qpos,
            self.delta_palm_pos,
            self.delta_palm_rot,
            self.object_pos,
            self.object_init_pos,
            self.object_height,
            object_not_toppled,
            object_up_dot,
            self.object_linvel,
            self.object_angvel,
            self.fingertip_pos,
            self.fingertip_force_sensors,
            self.actions,
            # --- align reward ---
            self.cfg.w_align_pos,
            self.cfg.w_align_rot,
            self.cfg.w_align_qpos,
            self.cfg.align_hand_pos_thresh,
            self.cfg.align_hand_rot_thresh,
            self.cfg.align_qpos_thresh,
            self.cfg.align_right_hand_dist_thresh,
            self.cfg.align_tip_sum_dist_thresh,
            # --- reach reward ---
            self.cfg.w_reach_palm,
            self.cfg.w_reach_tip_sum,
            # --- gated contact ---
            self.cfg.thumb_contact_force_thresh,
            self.cfg.contact_object_dist_thresh,
            # --- lift/hold ---
            self.cfg.goal_bonus_max_dist,
            self.cfg.goal_bonus_dist_scale,
            self.cfg.lift_height_thresh,
            self.cfg.goal_lift_height_offset,
            self.cfg.goal_lift_bias,
            self.cfg.goal_lift_dist_scale,
            self.cfg.hand_up_stage1_height_thresh,
            self.cfg.hand_up_stage2_height_thresh,
            self.cfg.hand_up_stage1_base,
            self.cfg.hand_up_stage1_action_scale,
            self.cfg.hand_up_stage2_reward,
            self.cfg.hand_up_stage2_dist_scale,
            # --- penalties ---
            self.cfg.action_penalty_scale,
            self.cfg.pre_lift_topple_penalty_scale,
            self.cfg.pre_lift_upright_penalty_scale,
            self.cfg.success_vel_penalty_scale,
            self.cfg.success_linvel_tol,
            self.cfg.success_angvel_tol,
        )

        if "log" not in self.extras:
            self.extras["log"] = dict()

        success_diag = self._compute_success_diagnostics()
        self.extras["log"]["success_rate"] = self.successes.mean()
        # self.extras["log"]["current_successes"] = self.current_successes.mean()
        # self.extras["log"]["consecutive_successes"] = self.consecutive_successes.mean()
        # self.extras["log"]["hold_steps_mean"] = self.success_hold_steps.float().mean()
        # self.extras["log"]["mean_tip_force"] = self.tip_force_magnitude.mean()
        self.extras["log"]["mean_lift_height"] = success_diag["mean_lift_height"]
        self.extras["log"]["diag_align_hand_pos_pass_rate"] = success_diag["align_hand_pos_pass"]
        self.extras["log"]["diag_align_hand_rot_pass_rate"] = success_diag["align_hand_rot_pass"]
        self.extras["log"]["diag_align_qpos_pass_rate"] = success_diag["align_qpos_pass"]
        self.extras["log"]["diag_align_right_hand_dist_pass_rate"] = success_diag["align_right_hand_dist_pass"]
        self.extras["log"]["diag_align_tip_sum_dist_pass_rate"] = success_diag["align_tip_sum_dist_pass"]
        self.extras["log"]["diag_pregrasp_reached_rate"] = self.pregrasp_reached.float().mean()
        # self.extras["log"]["diag_hold_pass_rate"] = success_diag["hold_pass"]
        self.extras["log"]["diag_lift_align_and_off_ground_rate"] = success_diag["lift_align_and_off_ground_pass"]
        self.extras["log"]["diag_lift_stage2_pass_rate"] = success_diag["lift_stage2_pass"]
        self.extras["log"]["diag_lift_goal_bonus_active_rate"] = success_diag["lift_goal_bonus_active"]
        self.extras["log"]["diag_lift_goal_dist_mean"] = success_diag["lift_goal_dist_mean"]
        self.extras["log"]["diag_object_upright_rate"] = success_diag["object_upright"]
        self.extras["log"]["diag_object_up_dot_mean"] = success_diag["object_up_dot_mean"]
        self.extras["log"]["diag_object_xy_dist_mean"] = success_diag["object_xy_dist_mean"]
        self.extras["log"]["diag_object_upright_err_mean"] = success_diag["object_upright_err_mean"]
        self.extras["log"]["reward_align_mean"] = align_reward.mean()
        self.extras["log"]["reward_reach_mean"] = reach_reward.mean()
        self.extras["log"]["reward_lift_mean"] = lift_reward.mean()
        self.extras["log"]["reward_goal_hand_mean"] = goal_hand_rew.mean()
        self.extras["log"]["reward_goal_bonus_mean"] = goal_bonus.mean()
        self.extras["log"]["reward_hand_up_mean"] = hand_up_reward.mean()
        self.extras["log"]["reward_pre_lift_upright_penalty_mean"] = pre_lift_upright_penalty.mean()
        self.extras["log"]["reward_pre_lift_topple_penalty_mean"] = pre_lift_topple_penalty.mean()
        self.extras["log"]["reward_vel_penalty_mean"] = vel_penalty.mean()

        total_reward, reward_invalid = self._sanitize_tensor(total_reward, clip_value=1.0e3)

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()

        fell = self.object_pos[:, 2] < (self.object_init_z[:, 0] - self.cfg.fall_dist)
        object_not_toppled, object_up_dot = self._compute_object_upright_mask()
        toppled = ~object_not_toppled
        # During warmup, ignore only joint-velocity spikes; always keep hard invalid checks
        # (NaN/Inf, huge pose/vel, bad quaternion norms) active.
        invalid_hard = self._compute_invalid_state_mask(ignore_joint_vel=True)

        warmup_active = self.episode_length_buf < self.cfg.invalid_joint_vel_warmup_steps

        # Keep only joint-velocity related invalid diagnostics.
        joint_vel_limit = self.cfg.joint_vel_abs_limit
        invalid_joint_vel_bad = torch.any(torch.abs(self.hand_dof_vel) > joint_vel_limit, dim=-1)
        invalid_joint_vel = invalid_joint_vel_bad & ~warmup_active
        invalid = invalid_hard | invalid_joint_vel
        joint_vel_abs = torch.abs(self.hand_dof_vel)
        joint_vel_abs_max = torch.max(joint_vel_abs)
        joint_vel_abs_mean = torch.mean(joint_vel_abs)
        joint_vel_over_limit_ratio = (joint_vel_abs > joint_vel_limit).float().mean()
        joint_vel_over_limit_per_joint = (joint_vel_abs > joint_vel_limit).float().mean(dim=0)
        joint_vel_over_limit_joint_max_ratio = torch.max(joint_vel_over_limit_per_joint)
        joint_vel_over_limit_joint_max_index_long = torch.argmax(joint_vel_over_limit_per_joint)
        joint_vel_over_limit_joint_max_index = joint_vel_over_limit_joint_max_index_long.float()
        top_joint_idx = int(joint_vel_over_limit_joint_max_index_long.item())
        top_joint_vel_abs = joint_vel_abs[:, top_joint_idx]
        top_joint_vel_abs_max = torch.max(top_joint_vel_abs)
        top_joint_vel_abs_mean = torch.mean(top_joint_vel_abs)
        top_joint_over_limit_env_count = (top_joint_vel_abs > joint_vel_limit).float().sum()
        root_lin_vel_norm = torch.norm(self.hand.data.root_lin_vel_w, p=2, dim=-1)
        root_ang_vel_norm = torch.norm(self.hand.data.root_ang_vel_w, p=2, dim=-1)
        root_lin_vel_max = torch.max(root_lin_vel_norm)
        root_lin_vel_mean = torch.mean(root_lin_vel_norm)
        root_ang_vel_max = torch.max(root_ang_vel_norm)
        root_ang_vel_mean = torch.mean(root_ang_vel_norm)

        success_done = (
            self.success_hold_steps >= self.cfg.success_hold_steps
            if self.cfg.terminate_on_success
            else torch.zeros_like(fell)
        )

        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = fell | toppled | invalid | success_done

        if "log" not in self.extras:
            self.extras["log"] = dict()
        self.extras["log"]["fell_env_count"] = fell.float().sum()
        self.extras["log"]["toppled_env_count"] = toppled.float().sum()
        # self.extras["log"]["diag_object_up_dot_min"] = object_up_dot.min()
        # self.extras["log"]["diag_object_up_dot_mean"] = object_up_dot.mean()
        # self.extras["log"]["invalid_env_count"] = invalid.float().sum()
        # self.extras["log"]["invalid_hard_env_count"] = invalid_hard.float().sum()
        # self.extras["log"]["invalid_joint_vel_env_count"] = invalid_joint_vel.float().sum()
        # self.extras["log"]["invalid_joint_vel_bad_count"] = invalid_joint_vel_bad.float().sum()
        # self.extras["log"]["success_done_env_count"] = success_done.float().sum()
        # self.extras["log"]["time_out_env_count"] = time_out.float().sum()
        # self.extras["log"]["diag_joint_vel_abs_max"] = joint_vel_abs_max
        # self.extras["log"]["diag_joint_vel_abs_mean"] = joint_vel_abs_mean
        # self.extras["log"]["diag_joint_vel_over_limit_ratio"] = joint_vel_over_limit_ratio
        # self.extras["log"]["diag_joint_vel_over_limit_joint_max_ratio"] = joint_vel_over_limit_joint_max_ratio
        # self.extras["log"]["diag_joint_vel_over_limit_joint_max_index"] = joint_vel_over_limit_joint_max_index
        # self.extras["log"]["diag_joint_vel_top_joint_abs_max"] = top_joint_vel_abs_max
        # self.extras["log"]["diag_joint_vel_top_joint_abs_mean"] = top_joint_vel_abs_mean
        # self.extras["log"]["diag_joint_vel_top_joint_over_limit_env_count"] = top_joint_over_limit_env_count
        # self.extras["log"]["diag_root_lin_vel_abs_max"] = root_lin_vel_max
        # self.extras["log"]["diag_root_lin_vel_abs_mean"] = root_lin_vel_mean
        # self.extras["log"]["diag_root_ang_vel_abs_max"] = root_ang_vel_max
        # self.extras["log"]["diag_root_ang_vel_abs_mean"] = root_ang_vel_mean
        # self.extras["log"]["diag_root_pos_err_norm_mean"] = self.root_pos_err_norm.mean()
        # self.extras["log"]["diag_root_rot_err_norm_mean"] = self.root_rot_err_norm.mean()
        # self.extras["log"]["diag_root_lin_vel_cmd_norm_mean"] = self.root_lin_vel_cmd_norm.mean()
        # self.extras["log"]["diag_root_lin_vel_actual_norm_mean"] = self.root_lin_vel_actual_norm.mean()
        # self.extras["log"]["diag_invalid_warmup_env_count"] = warmup_active.float().sum()

        resets = terminated | time_out
        num_resets = resets.float().sum()
        finished_cons_successes = torch.sum(self.successes * resets.float())
        self.current_successes = torch.where(resets, self.successes, self.current_successes)
        updated_consecutive = torch.where(
            num_resets > 0,
            self.cfg.av_factor * finished_cons_successes / num_resets + (1.0 - self.cfg.av_factor) * self.consecutive_successes,
            self.consecutive_successes,
        )
        self.consecutive_successes[:] = updated_consecutive

        return terminated, time_out

    def _compute_target_palm_pose_local(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert the sampled target palm pose from prior frame to env-local frame."""
        target_palm_pos_asset = (
            quat_apply(self.grasp_frame_quat_offset[env_ids], self.target_palm_pos[env_ids])
            + self.grasp_frame_pos_offset[env_ids]
        )
        target_palm_rot_asset = quat_mul(self.grasp_frame_quat_offset[env_ids], self.target_palm_rot[env_ids])
        target_palm_pos_local = self.object_pos[env_ids] + quat_apply(self.object_rot[env_ids], target_palm_pos_asset)
        target_palm_rot_w = self._safe_normalize_quat(quat_mul(self.object_rot[env_ids], target_palm_rot_asset))
        return target_palm_pos_local, target_palm_rot_w

    def _make_hand_reset_state(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Create a reset pose near the sampled target palm pose.

        For prior-driven training this keeps the initial palm pose close to the
        current sampled grasp, instead of relying on one object-level fixed reset
        pose that only matches one prior.
        """
        num_resets = env_ids.shape[0]
        obj_cfg = self.cfg.OBJECT_CFG
        hand_root_state = self.hand_default_root_state[env_ids].clone()

        use_target_reset = bool(self.cfg.use_target_relative_reset) and self.cfg.target_source != "external"
        if use_target_reset:
            target_pos_local, target_rot_w = self._compute_target_palm_pose_local(env_ids)
            up_axis_obj = torch.tensor(
                getattr(obj_cfg, "object_topple_axis", (0.0, 0.0, 1.0)),
                dtype=torch.float,
                device=self.device,
            ).unsqueeze(0)
            up_axis_obj = up_axis_obj / torch.linalg.norm(up_axis_obj, dim=-1, keepdim=True).clamp(min=1.0e-6)
            up_axis = quat_apply(self.object_rot[env_ids], up_axis_obj.expand(num_resets, -1))

            lateral = target_pos_local - self.object_pos[env_ids]
            lateral = lateral - torch.sum(lateral * up_axis, dim=-1, keepdim=True) * up_axis
            fallback_axis_obj = torch.tensor((1.0, 0.0, 0.0), dtype=torch.float, device=self.device).unsqueeze(0)
            fallback_lateral = quat_apply(self.object_rot[env_ids], fallback_axis_obj.expand(num_resets, -1))
            lateral_norm = torch.linalg.norm(lateral, dim=-1, keepdim=True)
            lateral_dir = torch.where(
                lateral_norm > 1.0e-5,
                lateral / lateral_norm.clamp(min=1.0e-5),
                fallback_lateral,
            )
            hand_reset_center = (
                target_pos_local
                + float(self.cfg.target_relative_reset_lateral_offset) * lateral_dir
                + float(self.cfg.target_relative_reset_vertical_offset) * up_axis
            )
            base_reset_quat = target_rot_w
        else:
            hand_reset_center = torch.tensor(
                obj_cfg.hand_reset_pos, dtype=torch.float, device=self.device
            ).unsqueeze(0).expand(num_resets, -1)
            base_reset_quat = torch.tensor(
                obj_cfg.hand_reset_quat, dtype=torch.float, device=self.device
            ).unsqueeze(0).expand(num_resets, -1)

        hand_reset_noise_t = torch.tensor(
            obj_cfg.hand_reset_pos_noise, dtype=torch.float, device=self.device
        ).unsqueeze(0).expand(num_resets, -1)
        rot_noise = obj_cfg.hand_reset_rot_noise if obj_cfg.hand_reset_rot_noise is not None else self.cfg.hand_reset_rot_noise
        hand_rot_noise_t = torch.tensor(
            rot_noise, dtype=torch.float, device=self.device
        ).unsqueeze(0).expand(num_resets, -1)

        hand_root_pos_local = (
            hand_reset_center
            + sample_uniform(-1.0, 1.0, (num_resets, 3), device=self.device) * hand_reset_noise_t
        )
        hand_root_pos_local = torch.clamp(
            hand_root_pos_local,
            min=self.hand_workspace_lower[env_ids],
            max=self.hand_workspace_upper[env_ids],
        )
        hand_root_state[:, 0:3] = hand_root_pos_local + self.scene.env_origins[env_ids]

        random_euler = sample_uniform(-1.0, 1.0, (num_resets, 3), device=self.device) * hand_rot_noise_t
        delta_root_rot = quat_from_euler_xyz(random_euler[:, 0], random_euler[:, 1], random_euler[:, 2])
        hand_root_state[:, 3:7] = self._safe_normalize_quat(quat_mul(delta_root_rot, base_reset_quat))
        hand_root_state[:, 7:] = 0.0
        return hand_root_state

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        # Pylance 将 _ALL_INDICES 视为可能为 None；用 assert 缩窄类型
        assert env_ids is not None, "_ALL_INDICES returned None"
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # env_ids 经上方两个 guard 后必为 Tensor；通过 as_tensor 再次归一化
        # 使 Pylance 能推断出 env_ids: torch.Tensor（对已是 Tensor 的输入为 no-op）
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # resets articulation and rigid body attributes
        super()._reset_idx(env_ids)

        num_resets = env_ids.shape[0]  # type: ignore[union-attr]

        # ── 重置物体到桌面位置 ──────────────────────────────────────────── #
        obj_cfg = self.cfg.OBJECT_CFG
        obj_state = torch.zeros((num_resets, 13), dtype=torch.float, device=self.device)
        obj_state[:, 0:3] = (
            torch.tensor(obj_cfg.object_table_pos, dtype=torch.float, device=self.device).unsqueeze(0)
            + self.scene.env_origins[env_ids]
        )
        obj_state[:, 3:7] = torch.tensor(
            obj_cfg.object_table_rot, dtype=torch.float, device=self.device
        ).unsqueeze(0).expand(num_resets, -1)
        self.object.write_root_pose_to_sim(obj_state[:, :7], env_ids)
        self.object.write_root_velocity_to_sim(obj_state[:, 7:], env_ids)
        self.object_init_z[env_ids, 0] = obj_state[:, 2]
        self.object_init_pos[env_ids] = obj_state[:, 0:3] - self.scene.env_origins[env_ids]

        # Reset finger joints from an open zero posture; the visual prior remains
        # only as target_qpos in observations/reward.
        dof_pos = torch.zeros_like(self.hand.data.default_joint_pos[env_ids])
        dof_pos = torch.clamp(
            dof_pos,
            min=self.hand_dof_lower_limits[env_ids],
            max=self.hand_dof_upper_limits[env_ids],
        )
        dof_vel = torch.zeros_like(self.hand.data.default_joint_vel[env_ids])

        self.prev_targets[env_ids] = dof_pos
        self.cur_targets[env_ids] = dof_pos

        # Sample the target before resetting the palm so reset can follow the
        # active prior instead of one object-level fixed hand pose.
        self._compute_intermediate_values()
        self._reset_target_pose(env_ids)
        hand_root_state = self._make_hand_reset_state(env_ids)

        self.hand.write_root_pose_to_sim(hand_root_state[:, :7], env_ids)
        self.hand.write_root_velocity_to_sim(hand_root_state[:, 7:], env_ids)
        self.hand_root_pos_targets[env_ids] = hand_root_state[:, 0:3]
        self.hand_root_rot_targets[env_ids] = hand_root_state[:, 3:7]
        self.root_lin_vel_cmd_filt[env_ids] = 0.0
        self.root_ang_vel_cmd_filt[env_ids] = 0.0
        self.hand.set_joint_position_target(dof_pos, env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)

        self.successes[env_ids] = 0
        self.current_successes[env_ids] = 0
        self.success_hold_steps[env_ids] = 0
        self.pregrasp_reached[env_ids] = False
        self._compute_intermediate_values()
        self._repair_invalid_resets(env_ids)

    def _repair_invalid_resets(self, env_ids: torch.Tensor) -> None:
        if not self.cfg.enable_reset_health_check:
            return

        invalid_mask = self._compute_invalid_state_mask()
        bad_env_ids = env_ids[invalid_mask[env_ids]]
        if bad_env_ids.numel() == 0:
            return

        repaired_total = 0
        for _ in range(self.cfg.reset_health_max_retries):
            if bad_env_ids.numel() == 0:
                break

            repaired_total += int(bad_env_ids.numel())
            num_bad = bad_env_ids.shape[0]

            obj_cfg = self.cfg.OBJECT_CFG
            obj_state = torch.zeros((num_bad, 13), dtype=torch.float, device=self.device)
            obj_state[:, 0:3] = (
                torch.tensor(obj_cfg.object_table_pos, dtype=torch.float, device=self.device).unsqueeze(0)
                + self.scene.env_origins[bad_env_ids]
            )
            obj_state[:, 3:7] = torch.tensor(
                obj_cfg.object_table_rot, dtype=torch.float, device=self.device
            ).unsqueeze(0).expand(num_bad, -1)
            self.object.write_root_pose_to_sim(obj_state[:, :7], bad_env_ids)
            self.object.write_root_velocity_to_sim(obj_state[:, 7:], bad_env_ids)
            self.object_init_z[bad_env_ids, 0] = obj_state[:, 2]
            self.object_init_pos[bad_env_ids] = obj_state[:, 0:3] - self.scene.env_origins[bad_env_ids]

            dof_pos = torch.zeros_like(self.hand.data.default_joint_pos[bad_env_ids])
            dof_pos = torch.clamp(
                dof_pos,
                min=self.hand_dof_lower_limits[bad_env_ids],
                max=self.hand_dof_upper_limits[bad_env_ids],
            )
            dof_vel = torch.zeros_like(self.hand.data.default_joint_vel[bad_env_ids])
            self.prev_targets[bad_env_ids] = dof_pos
            self.cur_targets[bad_env_ids] = dof_pos

            self._compute_intermediate_values()
            self._reset_target_pose(bad_env_ids)
            hand_root_state = self._make_hand_reset_state(bad_env_ids)

            self.hand.write_root_pose_to_sim(hand_root_state[:, :7], bad_env_ids)
            self.hand.write_root_velocity_to_sim(hand_root_state[:, 7:], bad_env_ids)
            self.hand_root_pos_targets[bad_env_ids] = hand_root_state[:, 0:3]
            self.hand_root_rot_targets[bad_env_ids] = hand_root_state[:, 3:7]
            self.root_lin_vel_cmd_filt[bad_env_ids] = 0.0
            self.root_ang_vel_cmd_filt[bad_env_ids] = 0.0
            self.hand.set_joint_position_target(dof_pos, env_ids=bad_env_ids)
            self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=bad_env_ids)

            self.successes[bad_env_ids] = 0
            self.current_successes[bad_env_ids] = 0
            self.success_hold_steps[bad_env_ids] = 0
            self.pregrasp_reached[bad_env_ids] = False

            self._compute_intermediate_values()

            invalid_mask = self._compute_invalid_state_mask()
            bad_env_ids = bad_env_ids[invalid_mask[bad_env_ids]]

        if "log" not in self.extras:
            self.extras["log"] = dict()
        self.extras["log"]["reset_repair_count"] = torch.tensor(float(repaired_total), device=self.device)

    def _reset_target_pose(self, env_ids):
        if self.cfg.target_source == "prior_pt":
            # 总是尝试 prior_pt；无先验的物体在 _set_prior_pt_targets 内自动回退 dummy
            self._set_prior_pt_targets(env_ids)
        elif self.cfg.target_source == "dummy":
            self._set_dummy_vision_targets(env_ids)
        else:
            # External 模式: 目标由外部 set_target_grasp() 注入，此处只做安全初始化
            self.target_qpos[env_ids] = 0.0
            self.target_palm_pos[env_ids] = 0.0
            self.target_palm_rot[env_ids] = 0.0
            self.target_palm_rot[env_ids, 0] = 1.0
            self.visual_feat_buf[env_ids] = 0.0

        self.reset_goal_buf[env_ids] = 0

    def _set_prior_pt_targets(self, env_ids: torch.Tensor) -> None:
        """从当前物体的多手势先验池中采样抓取目标。

        若有先验数据，每个 env 独立随机采样一条，加入小噪声后写入 target_*；
        若无先验数据，回退到 dummy 目标（_set_dummy_vision_targets）。

        所有分量（关节角、掌心位置、掌心朝向）均来自同一条先验，保证目标一致性。
        掌心位姿以当前物体配置的抓取先验帧表示。
        """
        priors = self._grasp_priors
        if priors is None:
            self._set_dummy_vision_targets(env_ids)
            return

        n_local = env_ids.numel()
        n_priors = priors["joints"].shape[0]
        sample_idx = torch.randint(0, n_priors, (n_local,), device=self.device)

        base_qpos = priors["joints"][sample_idx]
        lower = self.hand_dof_lower_limits[env_ids]
        upper = self.hand_dof_upper_limits[env_ids]
        self.target_qpos[env_ids] = torch.clamp(base_qpos, min=lower, max=upper)

        base_pos = priors["palm_pos"][sample_idx]
        pos_noise_scale = torch.tensor(
            self.cfg.dummy_palm_pos_obj_noise, dtype=torch.float, device=self.device
        ).unsqueeze(0)
        pos_noise = sample_uniform(-1.0, 1.0, (n_local, 3), device=self.device)
        self.target_palm_pos[env_ids] = base_pos + pos_noise_scale * pos_noise

        base_quat = priors["palm_quat"][sample_idx]
        rot_noise_scale = torch.tensor(
            self.cfg.dummy_palm_rot_obj_noise, dtype=torch.float, device=self.device
        ).unsqueeze(0)
        rot_noise_euler = sample_uniform(-1.0, 1.0, (n_local, 3), device=self.device) * rot_noise_scale
        delta_quat = quat_from_euler_xyz(
            rot_noise_euler[:, 0], rot_noise_euler[:, 1], rot_noise_euler[:, 2]
        )
        self.target_palm_rot[env_ids] = self._safe_normalize_quat(quat_mul(delta_quat, base_quat))
        self.visual_feat_buf[env_ids] = 0.0

    def _set_dummy_vision_targets(self, env_ids):
        """Generate pseudo-vision grasp targets for staged RL development.

        Targets are sampled from a fixed side-grasp prior in object frame, so the policy
        learns to approach a stable pregrasp instead of chasing a moving pseudo target.
        """
        num_resets = len(env_ids)

        # target qpos: explicit side-grasp finger template + small per-joint noise
        lower = self.hand_dof_lower_limits[env_ids]
        upper = self.hand_dof_upper_limits[env_ids]
        span = upper - lower
        prior_qpos = torch.tensor(self.cfg.dummy_qpos_prior, dtype=torch.float, device=self.device).unsqueeze(0)
        prior_qpos = prior_qpos.repeat(num_resets, 1)
        qpos_noise = sample_uniform(-1.0, 1.0, (num_resets, self.num_hand_dofs), device=self.device)
        target_qpos = prior_qpos + self.cfg.dummy_qpos_noise_scale * span * qpos_noise
        target_qpos = torch.clamp(target_qpos, min=lower, max=upper)
        self.target_qpos[env_ids] = target_qpos

        # target palm pose: config values are specified as world-frame offsets/orientations.
        # Explicitly transform to object frame so the prior is always expressed in the
        # object's local coordinate system, regardless of object orientation at reset.
        obj_rot_env = self.object_rot[env_ids]  # object rotation at reset (typically identity)
        obj_rot_inv = quat_conjugate(obj_rot_env)

        # Position: world-frame offset from object center → object frame
        pos_offset_world = torch.tensor(self.cfg.dummy_palm_pos_obj_offset, dtype=torch.float, device=self.device).repeat(num_resets, 1)
        pos_noise_scale = torch.tensor(
            self.cfg.dummy_palm_pos_obj_noise, dtype=torch.float, device=self.device
        ).repeat(num_resets, 1)
        pos_noise = sample_uniform(-1.0, 1.0, (num_resets, 3), device=self.device)
        pos_offset_world_noisy = pos_offset_world + pos_noise_scale * pos_noise
        self.target_palm_pos[env_ids] = quat_apply(obj_rot_inv, pos_offset_world_noisy)

        # Rotation: world-frame palm orientation → object frame
        base_rot_rpy = torch.tensor(self.cfg.dummy_palm_rot_obj_rpy, dtype=torch.float, device=self.device).repeat(
            num_resets, 1
        )
        rot_noise_scale = torch.tensor(
            self.cfg.dummy_palm_rot_obj_noise, dtype=torch.float, device=self.device
        ).repeat(num_resets, 1)
        rot_noise_euler = base_rot_rpy + sample_uniform(-1.0, 1.0, (num_resets, 3), device=self.device) * rot_noise_scale
        rot_world = quat_from_euler_xyz(rot_noise_euler[:, 0], rot_noise_euler[:, 1], rot_noise_euler[:, 2])
        self.target_palm_rot[env_ids] = self._safe_normalize_quat(
            quat_mul(obj_rot_inv, rot_world)
        )

        # keep visual feature disabled in current modular stage
        self.visual_feat_buf[env_ids] = 0.0

    def set_target_grasp(
        self,
        env_ids: torch.Tensor,
        target_qpos: torch.Tensor,
        target_palm_pos: torch.Tensor,
        target_palm_rot: torch.Tensor,
        visual_feat: torch.Tensor | None = None,
    ) -> None:
        safe_target_qpos = torch.nan_to_num(target_qpos, nan=0.0, posinf=0.0, neginf=0.0)
        safe_target_qpos = torch.clamp(
            safe_target_qpos,
            min=self.hand_dof_lower_limits[env_ids],
            max=self.hand_dof_upper_limits[env_ids],
        )
        safe_target_palm_pos = torch.nan_to_num(target_palm_pos, nan=0.0, posinf=0.0, neginf=0.0)
        safe_target_palm_rot = self._safe_normalize_quat(target_palm_rot)

        self.target_qpos[env_ids] = safe_target_qpos
        self.target_palm_pos[env_ids] = safe_target_palm_pos
        self.target_palm_rot[env_ids] = safe_target_palm_rot
        self.pregrasp_reached[env_ids] = False
        if visual_feat is not None:
            self.visual_feat_buf[env_ids] = visual_feat

    def _compute_intermediate_values(self):
        # data for hand
        self.fingertip_pos = self.hand.data.body_pos_w[:, self.finger_bodies]
        self.fingertip_pos -= self.scene.env_origins.repeat((1, self.num_fingertips)).reshape(
            self.num_envs, self.num_fingertips, 3
        )
        self.fingertip_velocities = self.hand.data.body_vel_w[:, self.finger_bodies]
        self.fingertip_force_sensors = self.hand.root_physx_view.get_link_incoming_joint_force()[:, self.finger_bodies]
        self.tip_force_magnitude = torch.norm(self.fingertip_force_sensors[..., :3], p=2, dim=-1)

        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel

        # palm pose in env-local frame
        self.palm_pos = self.hand.data.body_pos_w[:, self.palm_body_idx] - self.scene.env_origins
        self.palm_rot = self.hand.data.body_quat_w[:, self.palm_body_idx]

        # single-object setup: every env reads the same RigidObject view directly
        self.object_pos_w = self.object.data.root_pos_w
        self.object_rot_w = self.object.data.root_quat_w
        self.object_linvel_w = self.object.data.root_lin_vel_w
        self.object_angvel_w = self.object.data.root_ang_vel_w

        # data for object
        self.object_pos = self.object_pos_w - self.scene.env_origins
        self.object_rot = self.object_rot_w
        self.object_linvel = self.object_linvel_w
        self.object_angvel = self.object_angvel_w
        self.object_velocities = torch.cat([self.object_linvel_w, self.object_angvel_w], dim=-1)

        # Palm target is expressed in the per-object grasp-prior frame.  First
        # compute the palm pose in asset-local coordinates, then apply the
        # configured asset->grasp frame transform.
        current_palm_pos_asset = quat_apply(quat_conjugate(self.object_rot), self.palm_pos - self.object_pos)
        current_palm_rot_asset = quat_mul(quat_conjugate(self.object_rot), self.palm_rot)
        grasp_from_asset = quat_conjugate(self.grasp_frame_quat_offset)
        self.current_palm_pos_obj = quat_apply(
            grasp_from_asset,
            current_palm_pos_asset - self.grasp_frame_pos_offset,
        )
        self.current_palm_rot_obj = self._safe_normalize_quat(quat_mul(grasp_from_asset, current_palm_rot_asset))

        self.delta_qpos = self.hand_dof_pos - self.target_qpos
        self.delta_palm_pos = self.current_palm_pos_obj - self.target_palm_pos
        self.delta_palm_rot = quat_mul(self.current_palm_rot_obj, quat_conjugate(self.target_palm_rot))

        # object-centric quantities
        # height above initial resting position (positive = lifted)
        self.object_height = self.object_pos[:, 2] - self.object_init_z[:, 0]
        # position of object relative to palm, in env-local frame
        self.object_rel_palm_pos = self.object_pos - self.palm_pos

    def _update_pregrasp_latch(self) -> None:
        hand_pos_err = torch.clamp(torch.mean(torch.abs(self.delta_palm_pos), dim=-1), max=5.0)
        hand_rot_err = torch.clamp(
            2.0 * torch.acos(torch.clamp(torch.abs(self.delta_palm_rot[:, 0]), max=1.0)), max=3.14159
        )
        qpos_err = torch.mean(torch.abs(self.delta_qpos), dim=-1)
        right_hand_dist = torch.clamp(torch.norm(self.delta_palm_pos, p=2, dim=-1), max=5.0)
        pregrasp_now = (
            (hand_pos_err < self.cfg.align_hand_pos_thresh)
            & (hand_rot_err < self.cfg.align_hand_rot_thresh)
            & (qpos_err < self.cfg.align_qpos_thresh)
            & (right_hand_dist < self.cfg.align_right_hand_dist_thresh)
        )
        self.pregrasp_reached |= pregrasp_now

    def _compute_object_upright_mask(self) -> tuple[torch.Tensor, torch.Tensor]:
        obj_cfg = self.cfg.OBJECT_CFG
        object_up_dot = torch.ones(self.num_envs, dtype=torch.float, device=self.device)
        if not getattr(obj_cfg, "reset_on_object_topple", False):
            return torch.ones(self.num_envs, dtype=torch.bool, device=self.device), object_up_dot

        topple_axis = torch.tensor(
            getattr(obj_cfg, "object_topple_axis", (0.0, 0.0, 1.0)),
            dtype=torch.float,
            device=self.device,
        ).unsqueeze(0)
        topple_axis = topple_axis / torch.linalg.norm(topple_axis, dim=-1, keepdim=True).clamp(min=1.0e-6)
        topple_axis = topple_axis.expand(self.num_envs, -1)
        object_quat = self._safe_normalize_quat(self.object_rot)
        initial_object_quat = self._safe_normalize_quat(
            torch.tensor(obj_cfg.object_table_rot, dtype=torch.float, device=self.device)
            .unsqueeze(0)
            .expand(self.num_envs, -1)
        )
        current_up_axis = quat_apply(object_quat, topple_axis)
        initial_up_axis = quat_apply(initial_object_quat, topple_axis)
        object_up_dot = torch.sum(current_up_axis * initial_up_axis, dim=-1).clamp(min=-1.0, max=1.0)
        topple_angle = torch.tensor(
            getattr(obj_cfg, "object_topple_max_angle", 1.0471975511965976),
            dtype=torch.float,
            device=self.device,
        )
        object_not_toppled = object_up_dot >= torch.cos(topple_angle)
        return object_not_toppled, object_up_dot

    def compute_full_observations(self):
        """Policy observation for target-conditioned grasping.

        obs layout (total 194):
        hand_qpos(20) + hand_qvel(20) + current_palm_pos_obj(3) + current_palm_rot_obj(4)
        + fingertip_pos(15) + fingertip_vel(30) + prev_action(26)
        + fingertip_contact_magnitude(5)
        + object_pos(3) + object_rot(4) + object_linvel(3) + object_angvel(3)
        + object_height(1) + object_rel_palm_pos(3)
        + target_qpos(20) + delta_qpos(20)
        + target_palm_pos_obj(3) + target_palm_rot_obj(4)
        + delta_palm_pos_obj(3) + delta_palm_rot_obj(4)

        NOTE: current_palm_pos_obj and current_palm_rot_obj are expressed in the
        per-object grasp frame — the same frame as target_palm_pos/target_palm_rot
        loaded from the .pt prior (q[0:3] and q[3:9]).  For deployment on a real
        robot, compute:
            current_palm_pos_obj = R_obj^T * (palm_world - object_pos_world) - frame_offset
            current_palm_rot_obj = q_obj^{-1} * q_palm_world
        where (object_pos_world, q_obj) = T_table_object from pose estimation, and
        frame_offset = 0 for normal assets or a calibrated translation (such as
        nongfu_bottle's bottom-center offset) for shifted meshes.
        """
        obs_terms = [
            unscale(self.hand_dof_pos, self.hand_dof_lower_limits, self.hand_dof_upper_limits),
            self.cfg.vel_obs_scale * self.hand_dof_vel,
            self.current_palm_pos_obj,
            self.current_palm_rot_obj,
            self.fingertip_pos.view(self.num_envs, self.num_fingertips * 3),
            self.fingertip_velocities.view(self.num_envs, self.num_fingertips * 6),
            self.actions,
            self.cfg.fingertip_contact_obs_scale
            * torch.clamp(self.tip_force_magnitude, min=0.0, max=self.cfg.fingertip_contact_obs_clip),
            self.object_pos,
            self.object_rot,
            self.object_linvel,
            self.cfg.vel_obs_scale * self.object_angvel,
            # object-centric: height above table and position relative to palm
            self.object_height.unsqueeze(-1),
            self.object_rel_palm_pos,
            self.target_qpos,
            self.delta_qpos,
            self.target_palm_pos,
            self.target_palm_rot,
            self.delta_palm_pos,
            self.delta_palm_rot,
        ]
        if self.cfg.use_visual_features:
            obs_terms.append(0.1 * self.visual_feat_buf)
        obs = torch.cat(obs_terms, dim=-1)
        return obs

    def compute_full_state(self):
        """Critic state (asymmetric obs): same as policy obs for now."""
        return self.compute_full_observations()


    def _sanitize_tensor(self, tensor: torch.Tensor, clip_value: float) -> tuple[torch.Tensor, torch.Tensor]:
        invalid_mask = ~torch.isfinite(tensor)
        invalid_count = invalid_mask.sum()
        cleaned = torch.nan_to_num(tensor, nan=0.0, posinf=clip_value, neginf=-clip_value)
        cleaned = torch.clamp(cleaned, min=-clip_value, max=clip_value)
        return cleaned, invalid_count

    def _safe_normalize_quat(self, quat: torch.Tensor) -> torch.Tensor:
        quat = torch.nan_to_num(quat, nan=0.0, posinf=0.0, neginf=0.0)
        quat_norm = torch.linalg.norm(quat, dim=-1, keepdim=True)
        normalized = quat / quat_norm.clamp(min=1.0e-6)
        invalid_norm = ~torch.isfinite(quat_norm) | (quat_norm < 1.0e-6)
        identity_quat = torch.zeros_like(normalized)
        identity_quat[..., 0] = 1.0
        return torch.where(invalid_norm, identity_quat, normalized)

    def _compute_invalid_state_mask(self, ignore_joint_vel: bool = False) -> torch.Tensor:
        pos_limit = self.cfg.state_pos_abs_limit
        linvel_limit = self.cfg.state_linvel_abs_limit
        angvel_limit = self.cfg.state_angvel_abs_limit
        joint_pos_limit = self.cfg.joint_pos_abs_limit
        joint_vel_limit = self.cfg.joint_vel_abs_limit

        object_pos_bad = torch.any(torch.abs(self.object_pos) > pos_limit, dim=-1)
        palm_pos_bad = torch.any(torch.abs(self.palm_pos) > pos_limit, dim=-1)
        linvel_bad = torch.any(torch.abs(self.object_linvel) > linvel_limit, dim=-1)
        angvel_bad = torch.any(torch.abs(self.object_angvel) > angvel_limit, dim=-1)
        joint_pos_bad = torch.any(torch.abs(self.hand_dof_pos) > joint_pos_limit, dim=-1)
        joint_vel_bad = torch.any(torch.abs(self.hand_dof_vel) > joint_vel_limit, dim=-1)
        if ignore_joint_vel:
            joint_vel_bad = torch.zeros_like(joint_vel_bad)

        object_rot_norm = torch.linalg.norm(self.object_rot, dim=-1)
        palm_rot_norm = torch.linalg.norm(self.palm_rot, dim=-1)
        object_rot_bad = (object_rot_norm < self.cfg.quat_norm_min) | (object_rot_norm > self.cfg.quat_norm_max)
        palm_rot_bad = (palm_rot_norm < self.cfg.quat_norm_min) | (palm_rot_norm > self.cfg.quat_norm_max)

        finite_bad = (
            ~torch.isfinite(self.object_pos).all(dim=-1)
            | ~torch.isfinite(self.object_rot).all(dim=-1)
            | ~torch.isfinite(self.object_linvel).all(dim=-1)
            | ~torch.isfinite(self.object_angvel).all(dim=-1)
            | ~torch.isfinite(self.palm_pos).all(dim=-1)
            | ~torch.isfinite(self.palm_rot).all(dim=-1)
            | ~torch.isfinite(self.hand_dof_pos).all(dim=-1)
            | ~torch.isfinite(self.hand_dof_vel).all(dim=-1)
            | ~torch.isfinite(self.fingertip_pos).all(dim=(1, 2))
            | ~torch.isfinite(self.target_qpos).all(dim=-1)
            | ~torch.isfinite(self.target_palm_pos).all(dim=-1)
            | ~torch.isfinite(self.target_palm_rot).all(dim=-1)
        )

        return (
            finite_bad
            | object_pos_bad
            | palm_pos_bad
            | linvel_bad
            | angvel_bad
            | joint_pos_bad
            | joint_vel_bad
            | object_rot_bad
            | palm_rot_bad
        )

    def _compute_success_diagnostics(self) -> dict[str, torch.Tensor]:
        object_not_toppled, object_up_dot = self._compute_object_upright_mask()
        object_exp = self.object_pos.unsqueeze(1).expand_as(self.fingertip_pos)
        tip_dists = torch.norm(self.fingertip_pos - object_exp, p=2, dim=-1)
        tip_sum_dist = torch.clamp(tip_dists.sum(dim=-1), max=25.0)

        tip_force_mag = torch.norm(self.fingertip_force_sensors[..., :3], p=2, dim=-1)
        near_object = tip_dists < self.cfg.contact_object_dist_thresh
        object_contact = (tip_force_mag >= self.cfg.thumb_contact_force_thresh) & near_object
        thumb_contact = object_contact[:, 0]

        hand_pos_err = torch.clamp(torch.mean(torch.abs(self.delta_palm_pos), dim=-1), max=5.0)
        hand_rot_err = torch.clamp(
            2.0 * torch.acos(torch.clamp(torch.abs(self.delta_palm_rot[:, 0]), max=1.0)), max=3.14159
        )
        qpos_err = torch.mean(torch.abs(self.delta_qpos), dim=-1)
        right_hand_dist = torch.clamp(torch.norm(self.delta_palm_pos, p=2, dim=-1), max=5.0)
        align_hand_pos_pass = hand_pos_err < self.cfg.align_hand_pos_thresh
        align_hand_rot_pass = hand_rot_err < self.cfg.align_hand_rot_thresh
        align_qpos_pass = qpos_err < self.cfg.align_qpos_thresh
        align_right_hand_dist_pass = right_hand_dist < self.cfg.align_right_hand_dist_thresh
        align_tip_sum_dist_pass = tip_sum_dist < self.cfg.align_tip_sum_dist_thresh
        align_flag2_pass = align_tip_sum_dist_pass & align_right_hand_dist_pass
        align_flag5_pass = align_flag2_pass & align_hand_pos_pass & align_hand_rot_pass & align_qpos_pass
        # align_flag5_pass is a strict subset of align_flag2_pass.
        align_pass = align_flag2_pass

        valid_grasp_pass = align_flag5_pass

        object_linvel_norm = torch.norm(self.object_linvel, p=2, dim=-1)
        object_angvel_norm = torch.norm(self.object_angvel, p=2, dim=-1)
        hold_pass = (
            valid_grasp_pass
            & (self.object_height > self.cfg.hold_lift_thresh)
            & (object_linvel_norm < self.cfg.hold_linvel_thresh)
            & (object_angvel_norm < self.cfg.hold_angvel_thresh)
        )

        goal_target_pos = self.object_init_pos.clone()
        goal_target_pos[:, 2] = goal_target_pos[:, 2] + self.cfg.goal_lift_height_offset
        goal_dist = torch.norm(self.object_pos - goal_target_pos, p=2, dim=-1)
        object_xy_dist = torch.norm(self.object_pos[:, :2] - self.object_init_pos[:, :2], p=2, dim=-1)
        object_upright_err = 1.0 - object_up_dot
        lift_off_ground_pass = (self.object_height > self.cfg.lift_height_thresh) & object_not_toppled
        goal_bonus_active = align_pass & lift_off_ground_pass & (goal_dist <= self.cfg.goal_bonus_max_dist)
        lift_align_and_off_ground_pass = align_pass & lift_off_ground_pass
        lift_height_over_stage1_pass = self.object_height > self.cfg.hand_up_stage1_height_thresh
        lift_stage1_pass = (
            align_pass & lift_off_ground_pass & (self.object_height > self.cfg.hand_up_stage1_height_thresh)
        )
        lift_stage2_pass = align_pass & object_not_toppled & (self.object_height > self.cfg.hand_up_stage2_height_thresh)

        return {
            "align_pass": align_pass.float().mean(),
            "align_hand_pos_pass": align_hand_pos_pass.float().mean(),
            "align_hand_rot_pass": align_hand_rot_pass.float().mean(),
            "align_qpos_pass": align_qpos_pass.float().mean(),
            "align_right_hand_dist_pass": align_right_hand_dist_pass.float().mean(),
            "align_tip_sum_dist_pass": align_tip_sum_dist_pass.float().mean(),
            "align_flag2_pass": align_flag2_pass.float().mean(),
            "align_flag5_pass": align_flag5_pass.float().mean(),
            "thumb_contact": thumb_contact.float().mean(),
            "valid_grasp_pass": valid_grasp_pass.float().mean(),
            "hold_pass": hold_pass.float().mean(),
            "lift_off_ground_pass": lift_off_ground_pass.float().mean(),
            "lift_align_and_off_ground_pass": lift_align_and_off_ground_pass.float().mean(),
            "lift_height_over_stage1_pass": lift_height_over_stage1_pass.float().mean(),
            "lift_stage1_pass": lift_stage1_pass.float().mean(),
            "lift_stage2_pass": lift_stage2_pass.float().mean(),
            "lift_goal_bonus_active": goal_bonus_active.float().mean(),
            "lift_goal_hand_active": align_flag5_pass.float().mean(),
            "lift_goal_dist_mean": goal_dist.mean(),
            "mean_lift_height": self.object_height.mean(),
            "object_upright": object_not_toppled.float().mean(),
            "object_up_dot_mean": object_up_dot.mean(),
            "object_xy_dist_mean": object_xy_dist.mean(),
            "object_upright_err_mean": object_upright_err.mean(),
        }


@torch.jit.script
def scale(x, lower, upper):
    return 0.5 * (x + 1.0) * (upper - lower) + lower


@torch.jit.script
def unscale(x, lower, upper):
    # Protect against zero-width limits (upper == lower), which would create NaN/Inf.
    span = upper - lower
    eps = 1.0e-6
    safe_span = torch.where(torch.abs(span) > eps, span, torch.ones_like(span))
    normalized = (2.0 * x - upper - lower) / safe_span
    return torch.where(torch.abs(span) > eps, normalized, torch.zeros_like(normalized))


@torch.jit.script
def compute_grasp_reward(
    success_hold_steps: torch.Tensor,
    successes: torch.Tensor,
    delta_qpos: torch.Tensor,
    delta_palm_pos: torch.Tensor,
    delta_palm_rot: torch.Tensor,
    object_pos: torch.Tensor,
    object_init_pos: torch.Tensor,
    object_height: torch.Tensor,
    object_not_toppled: torch.Tensor,
    object_up_dot: torch.Tensor,
    object_linvel: torch.Tensor,
    object_angvel: torch.Tensor,
    fingertip_pos: torch.Tensor,
    fingertip_force_sensors: torch.Tensor,
    actions: torch.Tensor,
    # --- align reward ---
    w_align_pos: float,
    w_align_rot: float,
    w_align_qpos: float,
    align_hand_pos_thresh: float,
    align_hand_rot_thresh: float,
    align_qpos_thresh: float,
    align_right_hand_dist_thresh: float,
    align_tip_sum_dist_thresh: float,
    # --- reach reward ---
    w_reach_palm: float,
    w_reach_tip_sum: float,
    # --- contact gating ---
    thumb_contact_force_thresh: float,
    contact_object_dist_thresh: float,
    # --- lift/hold ---
    goal_bonus_max_dist: float,
    goal_bonus_dist_scale: float,
    lift_height_thresh: float,
    goal_lift_height_offset: float,
    goal_lift_bias: float,
    goal_lift_dist_scale: float,
    hand_up_stage1_height_thresh: float,
    hand_up_stage2_height_thresh: float,
    hand_up_stage1_base: float,
    hand_up_stage1_action_scale: float,
    hand_up_stage2_reward: float,
    hand_up_stage2_dist_scale: float,
    # --- penalties ---
    action_penalty_scale: float,
    pre_lift_topple_penalty_scale: float,
    pre_lift_upright_penalty_scale: float,
    success_vel_penalty_scale: float,
    success_linvel_tol: float,
    success_angvel_tol: float,
):
    object_exp = object_pos.unsqueeze(1).expand_as(fingertip_pos)
    tip_dists = torch.norm(fingertip_pos - object_exp, p=2, dim=-1)
    tip_sum_dist = torch.clamp(tip_dists.sum(dim=-1), max=25.0)

    tip_force_mag = torch.norm(fingertip_force_sensors[..., :3], p=2, dim=-1)
    near_object = tip_dists < contact_object_dist_thresh
    object_contact = (tip_force_mag >= thumb_contact_force_thresh) & near_object

    hand_pos_err = torch.clamp(torch.mean(torch.abs(delta_palm_pos), dim=-1), max=5.0)
    hand_rot_err = torch.clamp(2.0 * torch.acos(torch.clamp(torch.abs(delta_palm_rot[:, 0]), max=1.0)), max=3.14159)
    # Use per-joint mean absolute error instead of summed L1.
    # Summed L1 scales with DOF count and can saturate too early for 20-DOF hands.
    qpos_err_mean = torch.mean(torch.abs(delta_qpos), dim=-1)
    qpos_err = torch.clamp(qpos_err_mean, max=1.5)

    align_err = w_align_pos * hand_pos_err + w_align_rot * hand_rot_err + w_align_qpos * qpos_err
    align_reward = -0.5 * align_err

    # Linear reach shaping without exponentials: truncated hand-object and fingertip distances.
    right_hand_dist = torch.clamp(torch.norm(delta_palm_pos, p=2, dim=-1), max=5.0)
    reach_reward = -(w_reach_palm * right_hand_dist + w_reach_tip_sum * tip_sum_dist)

    align_hand_pos_pass = hand_pos_err < align_hand_pos_thresh
    align_hand_rot_pass = hand_rot_err < align_hand_rot_thresh
    align_qpos_pass = qpos_err_mean < align_qpos_thresh
    align_right_hand_dist_pass = right_hand_dist < align_right_hand_dist_thresh
    align_tip_sum_dist_pass = tip_sum_dist < align_tip_sum_dist_thresh

    align_flag2_pass = align_tip_sum_dist_pass & align_right_hand_dist_pass
    align_flag5_pass = align_flag2_pass & align_hand_pos_pass & align_hand_rot_pass & align_qpos_pass
    align_flag = torch.zeros_like(qpos_err, dtype=torch.long)
    align_flag = torch.where(align_flag2_pass, torch.full_like(align_flag, 2), align_flag)
    align_flag = torch.where(align_flag5_pass, torch.full_like(align_flag, 5), align_flag)
    align_pass = align_flag > 0
    valid_grasp_pass = align_flag == 5

    flag5_f = (align_flag == 5).to(object_pos.dtype)
    active_flag_f = (align_flag >= 2).to(object_pos.dtype)
    real_lift = (object_height > lift_height_thresh) & object_not_toppled
    real_lift_f = real_lift.to(object_pos.dtype)
    pre_lift_f = (~real_lift).to(object_pos.dtype)

    goal_target_pos = object_init_pos.clone()
    goal_target_pos[:, 2] = goal_target_pos[:, 2] + goal_lift_height_offset
    goal_dist = torch.norm(object_pos - goal_target_pos, p=2, dim=-1)
    object_upright_err = 1.0 - object_up_dot
    goal_bonus = torch.where(
        goal_dist <= goal_bonus_max_dist,
        1.0 / (1.0 + goal_bonus_dist_scale * goal_dist),
        torch.zeros_like(goal_dist),
    )
    goal_bonus = active_flag_f * real_lift_f * goal_bonus
    # Remove the hover local optimum: make goal-hand shaping zero at no-lift baseline.
    goal_hand_raw = goal_lift_bias - goal_lift_dist_scale * goal_dist
    goal_hand_baseline = goal_lift_bias - goal_lift_dist_scale * goal_lift_height_offset
    goal_hand_rew = flag5_f * torch.where(
        real_lift,
        goal_hand_raw - goal_hand_baseline,
        torch.zeros_like(goal_dist),
    )

    # Hand-up reward (flag==5) with two-stage shaping after real lift (>0 height).
    up_action = actions[:, 2]
    stage1_mask = (align_flag == 5) & real_lift & (object_height > hand_up_stage1_height_thresh)
    stage2_mask = (align_flag == 5) & object_not_toppled & (object_height > hand_up_stage2_height_thresh)
    hand_up_reward = torch.zeros_like(object_height)
    hand_up_reward = torch.where(
        stage1_mask,
        hand_up_stage1_base + hand_up_stage1_action_scale * up_action,
        hand_up_reward,
    )
    hand_up_reward = torch.where(
        stage2_mask,
        torch.clamp(hand_up_stage2_reward - hand_up_stage2_dist_scale * goal_dist, min=0.0),
        hand_up_reward,
    )

    lift_reward = goal_hand_rew + goal_bonus + hand_up_reward

    action_pen = action_penalty_scale * torch.sum(actions**2, dim=-1)
    pre_lift_upright_penalty = pre_lift_f * pre_lift_upright_penalty_scale * torch.clamp(object_upright_err, min=0.0)
    pre_lift_topple = (~object_not_toppled) & (successes < 0.5)
    pre_lift_topple_penalty = pre_lift_topple_penalty_scale * pre_lift_topple.to(object_pos.dtype)

    # Single-step success: any step satisfying success_mask permanently sets successes=1.
    # success_hold_steps kept for diagnostic logging only (consecutive count, resets on failure).
    success_mask = (align_flag >= 2) & real_lift & (goal_dist <= goal_bonus_max_dist)

    success_hold_steps = torch.where(
        success_mask,
        success_hold_steps + 1,
        torch.zeros_like(success_hold_steps),
    )

    successes = torch.maximum(successes, success_mask.to(successes.dtype))

    # Success-gated velocity penalty: dead-zone for sim noise, linear penalty beyond tolerance.
    success_gate = success_mask.to(object_linvel.dtype)
    linvel_norm = torch.norm(object_linvel, p=2, dim=-1)
    angvel_norm = torch.norm(object_angvel, p=2, dim=-1)
    linvel_excess = torch.clamp(linvel_norm - success_linvel_tol, min=0.0)
    angvel_excess = torch.clamp(angvel_norm - success_angvel_tol, min=0.0)
    vel_penalty = success_vel_penalty_scale * success_gate * (linvel_excess + angvel_excess)

    reward = (
        align_reward
        + reach_reward
        + lift_reward
        - action_pen
        - pre_lift_upright_penalty
        - pre_lift_topple_penalty
        - vel_penalty
    )

    return (
        reward,
        success_hold_steps,
        successes,
        align_reward,
        reach_reward,
        lift_reward,
        goal_hand_rew,
        goal_bonus,
        hand_up_reward,
        pre_lift_upright_penalty,
        pre_lift_topple_penalty,
        vel_penalty,
    )
