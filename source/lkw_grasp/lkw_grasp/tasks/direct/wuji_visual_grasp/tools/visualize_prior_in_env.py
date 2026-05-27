#!/usr/bin/env python3
"""Visualize a converted grasp prior in the actual IsaacLab scene.

This script is meant for checking whether the loaded .pt prior is converted
correctly before training:

* the Wuji hand is placed at the palm pose produced by the same prior loader
  used by the environment;
* the 20 finger joints are written in IsaacLab joint order;
* object raw-root, grasp-prior frame, and target palm frames are shown together.

Usage:
    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/direct/wuji_visual_grasp/tools/visualize_prior_in_env.py

Common options:
    --object nongfu_bottle
    --prior-index 0
    --top-k 0
"""

from __future__ import annotations

import argparse
import math

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Visualize an Wuji grasp prior after env-frame conversion.")
parser.add_argument("--object", type=str, default="nongfu_bottle", help="Object cfg name to visualize.")
parser.add_argument("--prior-index", type=int, default=0, help="Index within the loaded/sorted prior pool.")
parser.add_argument(
    "--top-k",
    type=int,
    default=-1,
    help="Prior top-k override. -1 uses the object cfg value; 0 loads all priors.",
)
parser.add_argument("--num-envs", type=int, default=1, help="Number of identical visualization envs to spawn.")
parser.add_argument("--env-spacing", type=float, default=0.9, help="Spacing between visualization envs.")
parser.add_argument("--physics-dt", type=float, default=1.0 / 120.0, help="Simulation dt.")
parser.add_argument(
    "--rot6d-mode",
    type=str,
    default="cfg",
    choices=["cfg", "gram_schmidt", "gendex_robust"],
    help="Override q[3:9] decoder. 'cfg' uses the object config value.",
)
parser.add_argument(
    "--show-orientation-candidates",
    action="store_true",
    help="Show 24 right-handed 90-degree palm-frame correction candidates, one per env.",
)
parser.add_argument(
    "--candidate-index",
    type=int,
    default=0,
    help="When not showing all candidates, apply this generated orientation-correction candidate.",
)
parser.add_argument(
    "--correction-side",
    type=str,
    default="post",
    choices=["post", "pre"],
    help="Apply candidate as q_prior*candidate (post/local-frame) or candidate*q_prior (pre/world-frame).",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

from isaaclab_tasks.direct.wuji_visual_grasp.wuji_visual_grasp_env_cfg import WujiVisualGraspEnvCfg
from isaaclab_tasks.direct.wuji_visual_grasp.grasp_prior_adapter import (
    quat_apply,
    quat_conjugate,
    quat_mul,
    quat_normalize,
)
from isaaclab_tasks.direct.wuji_visual_grasp.objects import (
    NONGFU_BOTTLE_CFG,
    WATER_SLDASM_V2_CFG,
    GraspObjectCfg,
)
from isaaclab_tasks.direct.wuji_visual_grasp.prior_loader import (
    GraspPriors,
    load_gendex_priors,
    load_ranked_priors,
)


def _object_cfg_table() -> dict[str, GraspObjectCfg]:
    cfgs = [NONGFU_BOTTLE_CFG, WATER_SLDASM_V2_CFG]
    return {cfg.name: cfg for cfg in cfgs}


OBJECT_CFG_TABLE = _object_cfg_table()
if args_cli.object not in OBJECT_CFG_TABLE:
    valid = ", ".join(sorted(OBJECT_CFG_TABLE.keys()))
    raise ValueError(f"Unknown object '{args_cli.object}'. Valid object names: {valid}")

OBJ_CFG = OBJECT_CFG_TABLE[args_cli.object]
TOP_K = OBJ_CFG.prior_top_k if args_cli.top_k < 0 else args_cli.top_k
BASE_ENV_CFG = WujiVisualGraspEnvCfg()
ROT6D_MODE = OBJ_CFG.prior_rot6d_mode if args_cli.rot6d_mode == "cfg" else args_cli.rot6d_mode


def _load_priors(obj_cfg: GraspObjectCfg, device: str, top_k: int, rot6d_mode: str) -> GraspPriors:
    if obj_cfg.ranked_prior_dir:
        return load_ranked_priors(
            obj_cfg.ranked_prior_dir,
            obj_cfg.ranked_prior_object_name or obj_cfg.name,
            device=device,
            top_k=top_k,
            rot6d_mode=rot6d_mode,
        )
    if obj_cfg.q_tra_prior_dirs:
        return load_gendex_priors(
            obj_cfg.q_tra_prior_dirs,
            device=device,
            top_k=top_k,
            rot6d_mode=rot6d_mode,
        )
    raise ValueError(f"Object '{obj_cfg.name}' has neither ranked_prior_dir nor q_tra_prior_dirs configured.")


def _as_pose(pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    return torch.cat((pos, quat_normalize(quat)), dim=-1)


def _quat_tuple_mul(q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _axis_angle_quat_tuple(axis: str, angle: float) -> tuple[float, float, float, float]:
    half = 0.5 * angle
    s = math.sin(half)
    if axis == "x":
        return (math.cos(half), s, 0.0, 0.0)
    if axis == "y":
        return (math.cos(half), 0.0, s, 0.0)
    if axis == "z":
        return (math.cos(half), 0.0, 0.0, s)
    raise ValueError(axis)


def _canonical_quat_key(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    norm = math.sqrt(sum(v * v for v in q))
    qn = tuple(v / norm for v in q)
    # q and -q represent the same rotation. Pick a stable sign for deduping.
    for v in qn:
        if abs(v) > 1.0e-8:
            if v < 0.0:
                qn = tuple(-x for x in qn)
            break
    return (round(qn[0], 6), round(qn[1], 6), round(qn[2], 6), round(qn[3], 6))


def _orientation_candidate_specs() -> list[tuple[str, tuple[float, float, float, float]]]:
    """Generate all 24 axis-aligned right-handed local-frame rotations."""

    identity = (1.0, 0.0, 0.0, 0.0)
    ops = [
        ("rx90", _axis_angle_quat_tuple("x", math.pi / 2)),
        ("rx-90", _axis_angle_quat_tuple("x", -math.pi / 2)),
        ("ry90", _axis_angle_quat_tuple("y", math.pi / 2)),
        ("ry-90", _axis_angle_quat_tuple("y", -math.pi / 2)),
        ("rz90", _axis_angle_quat_tuple("z", math.pi / 2)),
        ("rz-90", _axis_angle_quat_tuple("z", -math.pi / 2)),
    ]

    seen: dict[tuple[float, float, float, float], tuple[str, tuple[float, float, float, float]]] = {
        _canonical_quat_key(identity): ("identity", identity)
    }
    queue = [("identity", identity)]
    while queue and len(seen) < 24:
        label, quat = queue.pop(0)
        for op_label, op_quat in ops:
            new_quat = _quat_tuple_mul(quat, op_quat)
            key = _canonical_quat_key(new_quat)
            if key in seen:
                continue
            new_label = op_label if label == "identity" else f"{label}+{op_label}"
            seen[key] = (new_label, key)
            queue.append((new_label, key))

    specs = list(seen.values())
    specs.sort(key=lambda item: (0 if item[0] == "identity" else item[0].count("+") + 1, item[0]))
    return specs


def _select_orientation_corrections(num_envs: int, device: str) -> tuple[list[str], torch.Tensor]:
    specs = _orientation_candidate_specs()
    if args_cli.show_orientation_candidates:
        selected = specs[:num_envs]
    else:
        if args_cli.candidate_index < 0 or args_cli.candidate_index >= len(specs):
            raise IndexError(f"--candidate-index must be in [0, {len(specs) - 1}], got {args_cli.candidate_index}.")
        selected = [specs[args_cli.candidate_index]] * num_envs
    labels = [label for label, _ in selected]
    quats = torch.tensor([quat for _, quat in selected], dtype=torch.float32, device=device)
    return labels, quat_normalize(quats)


def _grasp_prior_pose_to_world(
    palm_pos_prior: torch.Tensor,
    palm_quat_prior: torch.Tensor,
    object_pos_w: torch.Tensor,
    object_quat_w: torch.Tensor,
    grasp_frame_pos_offset: torch.Tensor,
    grasp_frame_quat_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Invert the env's asset->grasp-frame transform for a target palm pose."""

    palm_pos_asset = grasp_frame_pos_offset + quat_apply(grasp_frame_quat_offset, palm_pos_prior)
    palm_quat_asset = quat_mul(grasp_frame_quat_offset, palm_quat_prior)

    palm_pos_w = object_pos_w + quat_apply(object_quat_w, palm_pos_asset)
    palm_quat_w = quat_mul(object_quat_w, palm_quat_asset)

    grasp_frame_pos_w = object_pos_w + quat_apply(object_quat_w, grasp_frame_pos_offset)
    grasp_frame_quat_w = quat_mul(object_quat_w, grasp_frame_quat_offset)
    return palm_pos_w, quat_normalize(palm_quat_w), grasp_frame_pos_w, quat_normalize(grasp_frame_quat_w)


def _compute_root_pose_for_palm_target(
    hand,
    palm_body_id: int,
    target_palm_pos_w: torch.Tensor,
    target_palm_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute root pose that places the palm body exactly at target pose.

    The current hand asset normally has root and palm frames coincident, but this
    keeps the visualizer robust if the USD root link changes later.
    """

    root_pos_w = hand.data.root_link_pose_w[:, :3]
    root_quat_w = hand.data.root_link_pose_w[:, 3:7]
    palm_pos_w = hand.data.body_pos_w[:, palm_body_id]
    palm_quat_w = hand.data.body_quat_w[:, palm_body_id]

    root_quat_inv = quat_conjugate(root_quat_w)
    palm_pos_root = quat_apply(root_quat_inv, palm_pos_w - root_pos_w)
    palm_quat_root = quat_mul(root_quat_inv, palm_quat_w)

    root_quat_target = quat_mul(target_palm_quat_w, quat_conjugate(palm_quat_root))
    root_pos_target = target_palm_pos_w - quat_apply(root_quat_target, palm_pos_root)
    return root_pos_target, quat_normalize(root_quat_target)


@configclass
class PriorVizSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.82, 0.82, 0.78)),
    )
    table = BASE_ENV_CFG.table_cfg.replace(prim_path="{ENV_REGEX_NS}/table")
    object = OBJ_CFG.object_cfg.replace(prim_path="{ENV_REGEX_NS}/object")
    hand = BASE_ENV_CFG.robot_cfg.replace(prim_path="{ENV_REGEX_NS}/Robot")


def _make_point_markers() -> VisualizationMarkers:
    cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/prior_key_points",
        markers={
            "object_root_red": sim_utils.SphereCfg(
                radius=0.011,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.12, 0.08)),
            ),
            "grasp_frame_green": sim_utils.SphereCfg(
                radius=0.011,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.85, 0.2)),
            ),
            "target_palm_blue": sim_utils.SphereCfg(
                radius=0.011,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.34, 1.0)),
            ),
        },
    )
    return VisualizationMarkers(cfg)


def _make_frame_markers() -> VisualizationMarkers:
    frame_cfg = FRAME_MARKER_CFG.copy()
    frame_cfg.markers["frame"].scale = (0.075, 0.075, 0.075)
    return VisualizationMarkers(frame_cfg.replace(prim_path="/Visuals/prior_frames"))


def _print_pose_summary(
    priors: GraspPriors,
    prior_index: int,
    object_pos_w: torch.Tensor,
    object_quat_w: torch.Tensor,
    grasp_frame_pos_w: torch.Tensor,
    grasp_frame_quat_w: torch.Tensor,
    target_palm_pos_w: torch.Tensor,
    target_palm_quat_w: torch.Tensor,
):
    p_prior = priors["palm_pos"][prior_index]
    q_prior = priors["palm_quat"][prior_index]
    rel_grasp_to_palm_w = target_palm_pos_w[0] - grasp_frame_pos_w[0]
    prior_source = "ranked .pt" if OBJ_CFG.ranked_prior_dir else "GenDex tra-*"
    print("\n[PriorViz] Loaded prior summary")
    print(f"  object:          {OBJ_CFG.name}")
    print(f"  prior source:    {prior_source}")
    print(f"  loaded priors:   {priors['joints'].shape[0]}  (top_k={TOP_K})")
    print(f"  selected index:  {prior_index}")
    print(f"  rot6d mode:      {ROT6D_MODE}")
    print("\n[PriorViz] Key poses, wxyz quaternions")
    print(f"  object root w:   pos={object_pos_w[0].tolist()} quat={object_quat_w[0].tolist()}")
    print(f"  grasp frame w:   pos={grasp_frame_pos_w[0].tolist()} quat={grasp_frame_quat_w[0].tolist()}")
    print(f"  palm prior frame pos={p_prior.tolist()} quat={q_prior.tolist()}")
    print(f"  palm world:      pos={target_palm_pos_w[0].tolist()} quat={target_palm_quat_w[0].tolist()}")
    print(f"  grasp->palm w:   {rel_grasp_to_palm_w.tolist()}  norm={rel_grasp_to_palm_w.norm().item():.4f} m")
    print("\n[PriorViz] Marker colors")
    print("  red   sphere/frame: object raw root")
    print("  green sphere/frame: grasp-prior frame (nongfu: bottle bottom-center axis frame)")
    print("  blue  sphere/frame: target palm pose from converted prior")


def main():
    candidate_specs = _orientation_candidate_specs()
    num_envs = args_cli.num_envs
    if args_cli.show_orientation_candidates and args_cli.num_envs == 1:
        num_envs = len(candidate_specs)

    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device, dt=args_cli.physics_dt)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[0.48, -0.72, 0.88], target=[0.0, -0.16, 0.60])

    scene_cfg = PriorVizSceneCfg(num_envs=num_envs, env_spacing=args_cli.env_spacing)
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    device = sim.device
    hand = scene["hand"]
    obj = scene["object"]

    priors = _load_priors(OBJ_CFG, device=device, top_k=TOP_K, rot6d_mode=ROT6D_MODE)
    if args_cli.prior_index < 0 or args_cli.prior_index >= priors["joints"].shape[0]:
        raise IndexError(
            f"--prior-index {args_cli.prior_index} is out of range for "
            f"{priors['joints'].shape[0]} loaded prior(s)."
        )

    pos_corr = torch.tensor(
        getattr(OBJ_CFG, "hand_frame_pos_correction", (0.0, 0.0, 0.0)),
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    quat_corr = torch.tensor(
        getattr(OBJ_CFG, "hand_frame_quat_correction", (1.0, 0.0, 0.0, 0.0)),
        dtype=torch.float32,
        device=device,
    )
    quat_corr = quat_corr / quat_corr.norm().clamp(min=1.0e-8)
    has_pos_corr = pos_corr.abs().max() > 1.0e-8
    has_quat_corr = (
        quat_corr - torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    ).abs().max() > 1.0e-5
    if has_pos_corr:
        base_quat = priors["palm_quat"]
        priors["palm_pos"] = priors["palm_pos"] + quat_apply(base_quat, pos_corr.expand_as(priors["palm_pos"]))
    if has_quat_corr:
        priors["palm_quat"] = quat_mul(
            priors["palm_quat"],
            quat_corr.unsqueeze(0).expand_as(priors["palm_quat"]),
        )
    if has_pos_corr or has_quat_corr:
        print(
            f"[PriorViz] Applied hand_frame correction "
            f"pos={getattr(OBJ_CFG, 'hand_frame_pos_correction', (0.0, 0.0, 0.0))} "
            f"quat={getattr(OBJ_CFG, 'hand_frame_quat_correction', (1.0, 0.0, 0.0, 0.0))}."
        )

    env_origins = scene.env_origins
    object_pos_w = torch.tensor(OBJ_CFG.object_table_pos, dtype=torch.float32, device=device).repeat(scene.num_envs, 1)
    object_pos_w = object_pos_w + env_origins
    object_quat_w = torch.tensor(OBJ_CFG.object_table_rot, dtype=torch.float32, device=device).repeat(scene.num_envs, 1)
    grasp_frame_pos_offset = torch.tensor(
        OBJ_CFG.grasp_frame_pos_offset, dtype=torch.float32, device=device
    ).repeat(scene.num_envs, 1)
    grasp_frame_quat_offset = torch.tensor(
        OBJ_CFG.grasp_frame_quat_offset, dtype=torch.float32, device=device
    ).repeat(scene.num_envs, 1)

    prior_index = args_cli.prior_index
    palm_pos_prior = priors["palm_pos"][prior_index : prior_index + 1].repeat(scene.num_envs, 1)
    palm_quat_prior = priors["palm_quat"][prior_index : prior_index + 1].repeat(scene.num_envs, 1)
    prior_joint_pos = priors["joints"][prior_index : prior_index + 1].repeat(scene.num_envs, 1)
    correction_labels, correction_quats = _select_orientation_corrections(scene.num_envs, device)
    if args_cli.correction_side == "post":
        palm_quat_prior = quat_mul(palm_quat_prior, correction_quats)
    else:
        palm_quat_prior = quat_mul(correction_quats, palm_quat_prior)

    target_palm_pos_w, target_palm_quat_w, grasp_frame_pos_w, grasp_frame_quat_w = _grasp_prior_pose_to_world(
        palm_pos_prior,
        palm_quat_prior,
        object_pos_w,
        object_quat_w,
        grasp_frame_pos_offset,
        grasp_frame_quat_offset,
    )

    actuated_joint_ids, actuated_joint_names = hand.find_joints(
        BASE_ENV_CFG.actuated_joint_names,
        preserve_order=True,
    )
    if actuated_joint_names != BASE_ENV_CFG.actuated_joint_names:
        print("[PriorViz] WARNING: resolved joint order differs from cfg.actuated_joint_names")
        print(f"  resolved: {actuated_joint_names}")

    palm_body_ids, palm_body_names = hand.find_bodies(BASE_ENV_CFG.palm_body_name, preserve_order=True)
    if not palm_body_ids:
        raise RuntimeError(f"Could not find palm body: {BASE_ENV_CFG.palm_body_name}")
    palm_body_id = palm_body_ids[0]
    print(f"[PriorViz] Palm body: {palm_body_names[0]} (id={palm_body_id})")

    joint_pos = hand.data.default_joint_pos.clone()
    joint_vel = torch.zeros_like(hand.data.default_joint_vel)
    lower = hand.data.soft_joint_pos_limits[:, actuated_joint_ids, 0]
    upper = hand.data.soft_joint_pos_limits[:, actuated_joint_ids, 1]
    clamped_prior_joint_pos = torch.clamp(prior_joint_pos, min=lower, max=upper)
    clamp_delta = torch.max(torch.abs(clamped_prior_joint_pos - prior_joint_pos)).item()
    if clamp_delta > 1.0e-5:
        print(f"[PriorViz] WARNING: prior joints were clamped by max {clamp_delta:.6f} rad.")
    joint_pos[:, actuated_joint_ids] = clamped_prior_joint_pos

    # Update once before computing the root correction, so body/root transforms are available.
    scene.update(sim.get_physics_dt())
    root_pos_w, root_quat_w = _compute_root_pose_for_palm_target(
        hand,
        palm_body_id,
        target_palm_pos_w,
        target_palm_quat_w,
    )
    hand_root_pose_w = _as_pose(root_pos_w, root_quat_w)
    object_root_pose_w = _as_pose(object_pos_w, object_quat_w)

    _print_pose_summary(
        priors,
        prior_index,
        object_pos_w,
        object_quat_w,
        grasp_frame_pos_w,
        grasp_frame_quat_w,
        target_palm_pos_w,
        target_palm_quat_w,
    )
    if args_cli.show_orientation_candidates:
        print("\n[PriorViz] Orientation candidates")
        print(f"  correction side: {args_cli.correction_side}")
        print("  Pick the env whose hand axes look correct, then rerun with --candidate-index N.")
        for env_i, label in enumerate(correction_labels):
            print(f"  env_{env_i:02d}: candidate_index={env_i:02d}  {label}")
    else:
        print("\n[PriorViz] Orientation correction")
        print(
            f"  candidate_index={args_cli.candidate_index}  "
            f"side={args_cli.correction_side}  label={correction_labels[0]}"
        )

    frame_markers = _make_frame_markers()
    point_markers = _make_point_markers()
    marker_pos = torch.cat((object_pos_w, grasp_frame_pos_w, target_palm_pos_w), dim=0)
    marker_quat = torch.cat((object_quat_w, grasp_frame_quat_w, target_palm_quat_w), dim=0)
    marker_indices = torch.cat(
        (
            torch.zeros(scene.num_envs, dtype=torch.long, device=device),
            torch.ones(scene.num_envs, dtype=torch.long, device=device),
            torch.full((scene.num_envs,), 2, dtype=torch.long, device=device),
        ),
        dim=0,
    )
    frame_marker_indices = torch.zeros(marker_pos.shape[0], dtype=torch.long, device=device)

    def write_visualization_state():
        obj.write_root_pose_to_sim(object_root_pose_w)
        obj.write_root_velocity_to_sim(torch.zeros((scene.num_envs, 6), dtype=torch.float32, device=device))
        hand.write_root_pose_to_sim(hand_root_pose_w)
        hand.write_root_velocity_to_sim(torch.zeros((scene.num_envs, 6), dtype=torch.float32, device=device))
        hand.write_joint_state_to_sim(joint_pos, joint_vel)
        hand.set_joint_position_target(joint_pos)
        frame_markers.visualize(marker_pos, marker_quat, marker_indices=frame_marker_indices)
        point_markers.visualize(marker_pos, marker_indices=marker_indices)

    write_visualization_state()
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

    actual_palm_pos_w = hand.data.body_pos_w[:1, palm_body_id]
    actual_palm_quat_w = hand.data.body_quat_w[:1, palm_body_id]
    palm_pos_err = torch.norm(actual_palm_pos_w - target_palm_pos_w[:1], dim=-1).item()
    palm_quat_dot = torch.abs(torch.sum(actual_palm_quat_w * target_palm_quat_w[:1], dim=-1)).clamp(max=1.0)
    palm_rot_err = (2.0 * torch.acos(palm_quat_dot)).item()
    print("\n[PriorViz] Sim placement check")
    print(f"  palm position error: {palm_pos_err:.6e} m")
    print(f"  palm rotation error: {palm_rot_err:.6e} rad")
    print("\n[PriorViz] Window is live. Close Isaac Sim to exit.")

    while simulation_app.is_running():
        write_visualization_state()
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())


if __name__ == "__main__":
    main()
    simulation_app.close()
