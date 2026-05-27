"""Canonical conversion utilities for grasp-prior ``.pt`` files.

The policy observation expects target palm pose in one canonical per-object
grasp frame.  This module keeps the file-format decoding and frame math in one
place so loaders and env code do not each carry their own assumptions.
"""

from __future__ import annotations

import torch


Rot6dMode = str


def normalize(v: torch.Tensor) -> torch.Tensor:
    return v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1.0e-8)


def quat_normalize(quat: torch.Tensor) -> torch.Tensor:
    return quat / torch.linalg.norm(quat, dim=-1, keepdim=True).clamp(min=1.0e-8)


def quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
    out = quat.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    q_vec = torch.zeros((*vec.shape[:-1], 4), dtype=vec.dtype, device=vec.device)
    q_vec[..., 1:] = vec
    return quat_mul(quat_mul(quat, q_vec), quat_conjugate(quat))[..., 1:]


def rotmat_from_ortho6d(poses: torch.Tensor, mode: Rot6dMode = "gram_schmidt") -> torch.Tensor:
    """Convert a 6D rotation tensor to rotation matrices.

    Supported modes:
    - ``gram_schmidt`` follows the q-file contract:
      x = normalize(q[3:6]), z = normalize(x cross q[6:9]), y = z cross x.
    - ``gendex_robust`` matches GenDexGrasp's symmetrical robust helper.
    """

    x_raw = poses[:, 0:3]
    y_raw = poses[:, 3:6]

    if mode == "gram_schmidt":
        x = normalize(x_raw)
        z = normalize(torch.cross(x, y_raw, dim=-1))
        y = torch.cross(z, x, dim=-1)
    elif mode == "gendex_robust":
        x = normalize(x_raw)
        y = normalize(y_raw)
        middle = normalize(x + y)
        orthmid = normalize(x - y)
        x = normalize(middle + orthmid)
        y = normalize(middle - orthmid)
        z = normalize(torch.cross(x, y, dim=-1))
    else:
        raise ValueError(f"Unsupported rot6d mode: {mode!r}")

    return torch.stack([x, y, z], dim=-1)


def rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices ``[B, 3, 3]`` to quaternions ``[B, 4]``."""

    B = R.shape[0]
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    s1 = torch.sqrt(torch.clamp(trace + 1.0, min=1e-10)) * 2
    q1 = torch.stack(
        [
            0.25 * s1,
            (R[:, 2, 1] - R[:, 1, 2]) / s1,
            (R[:, 0, 2] - R[:, 2, 0]) / s1,
            (R[:, 1, 0] - R[:, 0, 1]) / s1,
        ],
        dim=-1,
    )

    s2 = torch.sqrt(torch.clamp(1.0 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], min=1e-10)) * 2
    q2 = torch.stack(
        [
            (R[:, 2, 1] - R[:, 1, 2]) / s2,
            0.25 * s2,
            (R[:, 0, 1] + R[:, 1, 0]) / s2,
            (R[:, 0, 2] + R[:, 2, 0]) / s2,
        ],
        dim=-1,
    )

    s3 = torch.sqrt(torch.clamp(1.0 + R[:, 1, 1] - R[:, 0, 0] - R[:, 2, 2], min=1e-10)) * 2
    q3 = torch.stack(
        [
            (R[:, 0, 2] - R[:, 2, 0]) / s3,
            (R[:, 0, 1] + R[:, 1, 0]) / s3,
            0.25 * s3,
            (R[:, 1, 2] + R[:, 2, 1]) / s3,
        ],
        dim=-1,
    )

    s4 = torch.sqrt(torch.clamp(1.0 + R[:, 2, 2] - R[:, 0, 0] - R[:, 1, 1], min=1e-10)) * 2
    q4 = torch.stack(
        [
            (R[:, 1, 0] - R[:, 0, 1]) / s4,
            (R[:, 0, 2] + R[:, 2, 0]) / s4,
            (R[:, 1, 2] + R[:, 2, 1]) / s4,
            0.25 * s4,
        ],
        dim=-1,
    )

    diags = torch.stack([R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], dim=-1)
    largest_diag = torch.argmax(diags, dim=-1)

    c1 = trace > 0
    c2 = ~c1 & (largest_diag == 0)
    c3 = ~c1 & (largest_diag == 1)
    c4 = ~c1 & (largest_diag == 2)

    q = torch.zeros(B, 4, device=R.device, dtype=R.dtype)
    q = torch.where(c1.unsqueeze(-1), q1, q)
    q = torch.where(c2.unsqueeze(-1), q2, q)
    q = torch.where(c3.unsqueeze(-1), q3, q)
    q = torch.where(c4.unsqueeze(-1), q4, q)
    return quat_normalize(q)


def decode_q_pose(q: torch.Tensor, rot6d_mode: Rot6dMode = "gram_schmidt") -> tuple[torch.Tensor, torch.Tensor]:
    """Decode ``q[:9]`` into palm position and quaternion in the q-file frame."""

    q_2d = q.unsqueeze(0) if q.ndim == 1 else q
    palm_pos = q_2d[:, :3].float()
    rot6d = q_2d[:, 3:9].float()
    palm_quat = rotmat_to_quat_wxyz(rotmat_from_ortho6d(rot6d, mode=rot6d_mode))
    if q.ndim == 1:
        return palm_pos[0], palm_quat[0]
    return palm_pos, palm_quat


def transform_asset_pose_to_grasp_frame(
    palm_pos_asset: torch.Tensor,
    palm_quat_asset: torch.Tensor,
    grasp_frame_pos_offset: torch.Tensor,
    grasp_frame_quat_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Express a palm pose from asset-local coordinates in the grasp-prior frame.

    ``grasp_frame_*_offset`` describes the grasp frame pose in the asset frame.
    """

    q_grasp_asset = quat_conjugate(quat_normalize(grasp_frame_quat_offset))
    palm_pos_grasp = quat_apply(q_grasp_asset, palm_pos_asset - grasp_frame_pos_offset)
    palm_quat_grasp = quat_mul(q_grasp_asset, palm_quat_asset)
    return palm_pos_grasp, quat_normalize(palm_quat_grasp)
