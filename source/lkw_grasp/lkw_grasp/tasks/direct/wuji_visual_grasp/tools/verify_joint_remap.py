"""Verify GenDexGrasp → IsaacLab joint remapping and preview the loaded priors.

Usage (from IsaacLab workspace root, no Isaac Sim needed):
    python source/isaaclab_tasks/isaaclab_tasks/direct/wuji_visual_grasp/verify_joint_remap.py

What it checks:
  1. GenDexGrasp URDF joint list vs. IsaacLab joint list — side-by-side table.
  2. Permutation self-consistency (round-trip test).
  3. Loads all 64 .pt files, prints min/max/mean energy and joint ranges.
  4. Prints 3 sample priors in IsaacLab order (thumb/index/middle/ring/pinky groups).
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Make sure we can import prior_loader regardless of working directory.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))   # tools/
_TASK_DIR = os.path.dirname(_THIS_DIR)                    # wuji_visual_grasp/
if _TASK_DIR not in sys.path:
    sys.path.insert(0, _TASK_DIR)

import torch
from prior_loader import GENDEX_TO_ISAACLAB_PERM, ISAACLAB_TO_GENDEX_PERM, load_gendex_priors

# ---------------------------------------------------------------------------
# Known joint lists
# ---------------------------------------------------------------------------
GENDEX_JOINTS = [
    "right_hand_thumbIP_joint",   "right_hand_thumbMP_joint",
    "right_hand_thumbMIP_joint",  "right_hand_thumbDIP_joint",
    "right_hand_indexPIP_joint",  "right_hand_indexMP_joint",
    "right_hand_indexMIP_joint",  "right_hand_indexDIP_joint",
    "right_hand_middlePIP_joint", "right_hand_middleMP_joint",
    "right_hand_middleMIP_joint", "right_hand_middleDIP_joint",
    "right_hand_ringPIP_joint",   "right_hand_ringMP_joint",
    "right_hand_ringMIP_joint",   "right_hand_ringDIP_joint",
    "right_hand_pinkyPIP_joint",  "right_hand_pinkyMP_joint",
    "right_hand_pinkyMIP_joint",  "right_hand_pinkyDIP_joint",
]

ISAACLAB_JOINTS = [
    "right_hand_thumbMP_joint",   "right_hand_thumbMIP_joint",
    "right_hand_thumbIP_joint",   "right_hand_thumbDIP_joint",
    "right_hand_indexMP_joint",   "right_hand_indexMIP_joint",
    "right_hand_indexPIP_joint",  "right_hand_indexDIP_joint",
    "right_hand_middleMP_joint",  "right_hand_middleMIP_joint",
    "right_hand_middlePIP_joint", "right_hand_middleMIP_joint",  # note: middleMIP repeated in urdf (intentional cfg)
    "right_hand_ringMP_joint",    "right_hand_ringMIP_joint",
    "right_hand_ringPIP_joint",   "right_hand_ringDIP_joint",
    "right_hand_pinkyMP_joint",   "right_hand_pinkyMIP_joint",
    "right_hand_pinkyPIP_joint",  "right_hand_pinkyDIP_joint",
]

# Correct IsaacLab list (matches WujiVisualGraspEnvCfg.actuated_joint_names)
ISAACLAB_JOINTS = [
    "right_hand_thumbMP_joint",   "right_hand_thumbMIP_joint",
    "right_hand_thumbIP_joint",   "right_hand_thumbDIP_joint",
    "right_hand_indexMP_joint",   "right_hand_indexMIP_joint",
    "right_hand_indexPIP_joint",  "right_hand_indexDIP_joint",
    "right_hand_middleMP_joint",  "right_hand_middleMIP_joint",
    "right_hand_middlePIP_joint", "right_hand_middleDIP_joint",
    "right_hand_ringMP_joint",    "right_hand_ringMIP_joint",
    "right_hand_ringPIP_joint",   "right_hand_ringDIP_joint",
    "right_hand_pinkyMP_joint",   "right_hand_pinkyMIP_joint",
    "right_hand_pinkyPIP_joint",  "right_hand_pinkyDIP_joint",
]


def check_permutation():
    print("=" * 70)
    print("STEP 1 — Side-by-side joint mapping (GD index → IL index → joint name)")
    print("=" * 70)
    header = f"{'IL idx':>6}  {'IL joint':<36}  {'GD idx':>6}  {'GD joint'}"
    print(header)
    print("-" * 70)
    ok = True
    for il_idx in range(20):
        gd_idx = GENDEX_TO_ISAACLAB_PERM[il_idx]
        il_name = ISAACLAB_JOINTS[il_idx]
        gd_name = GENDEX_JOINTS[gd_idx]
        match = "OK" if il_name == gd_name else "MISMATCH !!!"
        if match != "OK":
            ok = False
        print(f"  {il_idx:>4}  {il_name:<36}  {gd_idx:>6}  {gd_name}  {match}")
    print()
    if ok:
        print(">>> All 20 joints match — permutation is correct.\n")
    else:
        print(">>> MISMATCH DETECTED — review GENDEX_TO_ISAACLAB_PERM.\n")

    print("STEP 2 — Round-trip test (perm then inverse)")
    perm = torch.tensor(GENDEX_TO_ISAACLAB_PERM)
    inv_perm = torch.tensor(ISAACLAB_TO_GENDEX_PERM)
    identity = torch.arange(20)
    fwd = identity[perm]
    rt = fwd[inv_perm]
    if torch.equal(rt, identity):
        print(">>> Round-trip test PASSED.\n")
    else:
        print(">>> Round-trip test FAILED:", rt.tolist(), "\n")


def check_priors(tra_dir: str):
    print("=" * 70)
    print(f"STEP 3 — Load priors from: {tra_dir}")
    print("=" * 70)
    if not os.path.isdir(tra_dir):
        print(f"ERROR: directory not found: {tra_dir}")
        return

    import glob
    pt_files = sorted(glob.glob(os.path.join(tra_dir, "tra-*.pt")))
    if not pt_files:
        print("ERROR: no tra-*.pt files found.")
        return
    print(f"Found {len(pt_files)} .pt files.\n")

    energies = []
    for pt_file in pt_files:
        data = torch.load(pt_file, map_location="cpu")
        best_e = data["energy"].min().item()
        energies.append(best_e)
    energies_t = torch.tensor(energies)
    print(f"Min-energy per file — min={energies_t.min():.4f}  max={energies_t.max():.4f}  "
          f"mean={energies_t.mean():.4f}  median={energies_t.median():.4f}\n")

    priors = load_gendex_priors(tra_dir, device="cpu")
    joints   = priors["joints"]    # [N, 20]
    palm_pos = priors["palm_pos"]  # [N, 3]
    palm_quat = priors["palm_quat"]  # [N, 4]

    print(f"joints  shape: {joints.shape}   dtype: {joints.dtype}")
    print(f"palm_pos shape: {palm_pos.shape}  dtype: {palm_pos.dtype}")
    print(f"palm_quat shape: {palm_quat.shape} dtype: {palm_quat.dtype}")
    print(f"palm_quat norm — mean={palm_quat.norm(dim=-1).mean():.6f}  "
          f"min={palm_quat.norm(dim=-1).min():.6f}\n")

    print(f"Joint-wise range (across all priors):")
    print(f"  min per joint: {joints.min(0).values.tolist()}")
    print(f"  max per joint: {joints.max(0).values.tolist()}")
    print(f"Palm pos range (object frame, metres):")
    print(f"  min xyz: {palm_pos.min(0).values.tolist()}")
    print(f"  max xyz: {palm_pos.max(0).values.tolist()}\n")

    print("STEP 4 — Sample priors (first 3 files), grouped by finger:")
    finger_labels = ["thumb", "index", "middle", "ring ", "pinky"]
    for sample_i in range(min(3, joints.shape[0])):
        j = joints[sample_i]   # [20]
        pos = palm_pos[sample_i]
        quat = palm_quat[sample_i]
        print(f"\n  Prior #{sample_i:02d}  (energy={energies[sample_i]:.4f})")
        print(f"    palm_pos  (obj frame): x={pos[0]:+.4f}  y={pos[1]:+.4f}  z={pos[2]:+.4f}")
        print(f"    palm_quat (w,x,y,z):   {quat.tolist()}")
        for f_i, label in enumerate(finger_labels):
            vals = j[f_i * 4 : (f_i + 1) * 4].tolist()
            vals_str = "  ".join(f"{v:+.4f}" for v in vals)
            print(f"    {label}: {vals_str}   (MP, MIP, IP, DIP)")


if __name__ == "__main__":
    check_permutation()

    tra_dir = os.path.join(_THIS_DIR, "test2", "tra_dir")
    check_priors(tra_dir)
