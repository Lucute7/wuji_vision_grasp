"""Load GenDexGrasp .pt grasp priors and convert to IsaacLab format.

q_tra layout per particle: [xyz(3) | rot6d(6) | joints(20)] = 29 values
  - xyz:    GenDexGrasp hand-root position in the object-centric frame (metres)
  - rot6d:  GenDexGrasp hand-root orientation. Default decoder follows the q-file contract:
            x = normalize(q[3:6]), z = normalize(x cross q[6:9]), y = z cross x.
  - joints: 20 joint angles (GenDexGrasp URDF revolute-joint order)

GenDexGrasp URDF joint order (right_hand_only.urdf, revolute joints in declaration order):
  idx  0  thumbIP,  1  thumbMP,  2  thumbMIP,  3  thumbDIP,
  idx  4  indexPIP, 5  indexMP,  6  indexMIP,  7  indexDIP,
  idx  8  middlePIP,9  middleMP, 10 middleMIP, 11 middleDIP,
  idx 12  ringPIP, 13  ringMP,  14  ringMIP,  15  ringDIP,
  idx 16  pinkyPIP,17  pinkyMP, 18  pinkyMIP, 19  pinkyDIP,

IsaacLab joint order (WujiVisualGraspEnvCfg.actuated_joint_names):
  idx  0  thumbMP,  1 thumbMIP,  2  thumbIP,   3  thumbDIP,
  idx  4  indexMP,  5 indexMIP,  6  indexPIP,  7  indexDIP,
  idx  8  middleMP, 9 middleMIP, 10 middlePIP, 11 middleDIP,
  idx 12  ringMP,  13 ringMIP,  14  ringPIP,  15  ringDIP,
  idx 16  pinkyMP, 17 pinkyMIP, 18  pinkyPIP, 19  pinkyDIP,

Permutation rule (per-finger, 4-joint block):
  GenDexGrasp: [IP=0, MP=1, MIP=2, DIP=3]
  IsaacLab:    [MP=1, MIP=2, IP=0, DIP=3]
  => within each block: IsaacLab[i] = GenDexGrasp[perm_4[i]], perm_4 = [1, 2, 0, 3]

Coordinate-system note:
  - xyz / rot6d are defined in GenDexGrasp's object-centric frame (object at origin).
  - The root frame inside q may differ from IsaacLab's tracked palm/body frame.
    Object configs can provide a fixed hand-frame correction that is applied after
    loading the raw q_tra prior.
  - IsaacLab quaternion convention: (w, x, y, z).
"""

from __future__ import annotations

import glob
import os
from typing import TypedDict

import torch

try:
    from .grasp_prior_adapter import (
        decode_q_pose,
        rotmat_from_ortho6d as _adapter_rotmat_from_ortho6d,
        rotmat_to_quat_wxyz as _adapter_rotmat_to_quat_wxyz,
    )
except ImportError:  # support direct execution from tools/
    from grasp_prior_adapter import (  # type: ignore[no-redef]
        decode_q_pose,
        rotmat_from_ortho6d as _adapter_rotmat_from_ortho6d,
        rotmat_to_quat_wxyz as _adapter_rotmat_to_quat_wxyz,
    )


# ---------------------------------------------------------------------------
# Joint-ordering permutation
# ---------------------------------------------------------------------------

# Permutation: IsaacLab[i] = GenDexGrasp[ GENDEX_TO_ISAACLAB_PERM[i] ]
GENDEX_TO_ISAACLAB_PERM: list[int] = [
    1,  2,  0,  3,   # thumb
    5,  6,  4,  7,   # index
    9, 10,  8, 11,   # middle
   13, 14, 12, 15,   # ring
   17, 18, 16, 19,   # pinky
]

# Inverse permutation: GenDexGrasp[i] = IsaacLab[ ISAACLAB_TO_GENDEX_PERM[i] ]
ISAACLAB_TO_GENDEX_PERM: list[int] = [0] * 20
for _il, _gd in enumerate(GENDEX_TO_ISAACLAB_PERM):
    ISAACLAB_TO_GENDEX_PERM[_gd] = _il


# ---------------------------------------------------------------------------
# Rotation helpers (pure PyTorch, no external dependencies)
# ---------------------------------------------------------------------------

def _rotmat_from_ortho6d(poses: torch.Tensor, mode: str = "gram_schmidt") -> torch.Tensor:
    """Backward-compatible wrapper around :mod:`grasp_prior_adapter`."""

    return _adapter_rotmat_from_ortho6d(poses, mode=mode)


def _rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Backward-compatible wrapper around :mod:`grasp_prior_adapter`."""

    return _adapter_rotmat_to_quat_wxyz(R)


def _torch_load_compat(path: str, map_location: str = "cpu") -> dict:
    """Load a torch checkpoint across old and new PyTorch versions.

    Newer PyTorch versions accept ``weights_only=False`` on :func:`torch.load`,
    while older versions (for example torch 1.12 in some GenDex environments)
    raise ``TypeError`` for that keyword.  We only need the plain dict payload,
    so falling back to the legacy call is safe here.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class GraspPriors(TypedDict):
    """Return type of :func:`load_gendex_priors`."""

    joints: torch.Tensor
    """float32 [N, 20] – joint angles in IsaacLab ordering."""

    palm_pos: torch.Tensor
    """float32 [N, 3] – palm position in object frame (metres)."""

    palm_quat: torch.Tensor
    """float32 [N, 4] – palm orientation quaternion (w, x, y, z) in object frame."""


def load_gendex_priors(
    tra_dir: str | list[str],
    device: str = "cpu",
    top_k: int = 0,
    rot6d_mode: str = "gram_schmidt",
) -> GraspPriors:
    """Load ``tra-*.pt`` files and extract the lowest-energy grasp prior per file.

    多目录支持
    ----------
    ``tra_dir`` 可以是单个目录字符串，也可以是目录列表。
    当传入列表时，各目录下的候选先验会先分别加载，然后合并成一个统一的候选池
    再进行排序和 top-k 截取。这使得同一个物体可以融合多个手型 / 多批次的先验。

    先验选取逻辑
    ------------
    1. 对每个 .pt 文件：从 ``q_tra`` 的所有粒子中取 ``energy`` 最小的一个作为
       该接触图的最优候选。
    2. 将所有候选按 energy 升序排列（跨目录统一排序）。
    3. 若 ``top_k > 0``，保留最低 energy 的前 k 个；否则保留全部。

    Args:
        tra_dir: 单个目录路径 **或** 目录路径列表，每个目录含 ``tra-*.pt`` 文件。
        device:  返回张量所在的 PyTorch 设备。
        top_k:   保留 energy 最低的前 k 个先验（0 = 保留全部）。
        rot6d_mode: 6D rotation decoder. ``gram_schmidt`` matches the q-file
            contract; ``gendex_robust`` preserves the old symmetrical decoder.

    Returns:
        :class:`GraspPriors` dict，包含 ``joints``、``palm_pos``、``palm_quat``。

    Raises:
        FileNotFoundError: 所有目录下均未找到 ``tra-*.pt`` 文件时抛出。
    """
    # 统一转为列表，允许单字符串调用
    if isinstance(tra_dir, str):
        tra_dir = [tra_dir]

    # 收集所有目录下的 .pt 文件
    pt_files: list[str] = []
    for d in tra_dir:
        found = sorted(glob.glob(os.path.join(d, "tra-*.pt")))
        pt_files.extend(found)

    if not pt_files:
        raise FileNotFoundError(
            f"No tra-*.pt files found in any of the provided directories: {tra_dir}"
        )

    perm = torch.tensor(GENDEX_TO_ISAACLAB_PERM, dtype=torch.long)

    joint_list: list[torch.Tensor] = []
    pos_list: list[torch.Tensor] = []
    rot6d_list: list[torch.Tensor] = []
    energy_list: list[float] = []

    for pt_file in pt_files:
        data: dict = _torch_load_compat(pt_file, map_location="cpu")
        energy: torch.Tensor = data["energy"]   # [num_particles]
        q_tra: torch.Tensor = data["q_tra"]     # [num_particles, 1, 29]

        best_idx = int(energy.argmin().item())
        q = q_tra[best_idx, 0].float()          # [29]
        energy_list.append(float(energy[best_idx].item()))

        # q layout: xyz(3) | rot6d(6) | joints(20)
        palm_pos, _ = decode_q_pose(q, rot6d_mode=rot6d_mode)
        pos_list.append(palm_pos)
        rot6d_list.append(q[3:9])
        joints_gd = q[9:]                        # [20] GenDexGrasp order
        joint_list.append(joints_gd[perm])       # [20] IsaacLab order

    joints = torch.stack(joint_list, dim=0).float()   # [N, 20]
    palm_pos = torch.stack(pos_list, dim=0).float()   # [N, 3]
    rot6d_all = torch.stack(rot6d_list, dim=0).float()  # [N, 6]
    rotmat = _rotmat_from_ortho6d(rot6d_all, mode=rot6d_mode)  # [N, 3, 3]
    palm_quat = _rotmat_to_quat_wxyz(rotmat)            # [N, 4]

    # Sort all candidates by energy (ascending) and optionally keep top-k.
    energy_t = torch.tensor(energy_list, dtype=torch.float32)   # [N]
    sorted_idx = torch.argsort(energy_t)                         # ascending
    if top_k > 0:
        sorted_idx = sorted_idx[:top_k]

    joints   = joints[sorted_idx].to(device=device)
    palm_pos = palm_pos[sorted_idx].to(device=device)
    palm_quat = palm_quat[sorted_idx].to(device=device)

    return GraspPriors(joints=joints, palm_pos=palm_pos, palm_quat=palm_quat)


def load_ranked_priors(
    prior_dir: str,
    object_name: str,
    device: str = "cpu",
    top_k: int = 0,
    rot6d_mode: str = "gram_schmidt",
) -> GraspPriors:
    """Load ranked single-pose grasp priors for one object.

    Ranked prior 格式说明
    ---------------------
    每个 ``.pt`` 文件表示针对 *一个物体* 已经预先筛选好的单条抓取姿势，
    文件命名规则为::

        {dataset}_{object_name}_rank{N}_e{energy}.pt

    例如: ``nongfu_bottle_rank01_e0.2899.pt``

    文件内字段:

    * ``object_name``  (str)   – 物体名称，格式为 ``dataset+object``（含 ``+``），
      例如 ``contactdb+alarm_clock``。
    * ``energy``       (float) – 已选最优粒子的 energy 标量（越低越好）。
    * ``q``            (Tensor [29]) – xyz(3) | rot6d(6) | joints(20)，
      与 ``load_gendex_priors`` 的粒子向量格式完全相同。
    * ``joint_angles`` (Tensor [20]) – 等同于 ``q[9:29]``，方便使用的冗余字段。

    与 ``load_gendex_priors`` 的关键区别
    -------------------------------------
    * 每个文件已经是一个预选最优粒子，无需再做 ``argmin``。
    * 文件按 rank（文件名中的数字）升序加载，rank 和 energy 通常一致，
      但以 ``energy`` 字段为最终排序依据。

    Args:
        prior_dir:   ranked .pt 先验目录路径。
        object_name: 物体名称前缀，例如 ``nongfu_bottle``。
        device:      返回张量所在的 PyTorch 设备。
        top_k:       按 energy 升序后保留前 k 条先验；0 = 保留全部。
        rot6d_mode:  6D rotation decoder. ``gram_schmidt`` matches the q-file
                     contract; ``gendex_robust`` preserves the old symmetrical decoder.

    Returns:
        :class:`GraspPriors` dict，包含 ``joints``、``palm_pos``、``palm_quat``。

    Raises:
        FileNotFoundError: 指定目录下未找到该物体的任何 ``.pt`` 文件时抛出。
    """
    name_under = object_name.replace('+', '_')   # contactdb_alarm_clock

    pattern = os.path.join(prior_dir, f"{name_under}_rank*.pt")
    pt_files = sorted(glob.glob(pattern))

    if not pt_files:
        raise FileNotFoundError(
            f"No ranked prior files found for object '{object_name}' "
            f"in directory: {prior_dir}\n"
            f"  (searched pattern: {pattern})"
        )

    perm = torch.tensor(GENDEX_TO_ISAACLAB_PERM, dtype=torch.long)

    joint_list: list[torch.Tensor] = []
    pos_list: list[torch.Tensor] = []
    rot6d_list: list[torch.Tensor] = []
    energy_list: list[float] = []

    for pt_file in pt_files:
        data: dict = _torch_load_compat(pt_file, map_location="cpu")
        q: torch.Tensor = data["q"].float()   # [29]
        energy_val: float = float(data["energy"])

        palm_pos, _ = decode_q_pose(q, rot6d_mode=rot6d_mode)
        pos_list.append(palm_pos)
        rot6d_list.append(q[3:9])
        joints_gd = q[9:]                          # [20] GenDexGrasp order
        joint_list.append(joints_gd[perm])         # [20] IsaacLab order
        energy_list.append(energy_val)

    joints    = torch.stack(joint_list, dim=0).float()    # [N, 20]
    palm_pos  = torch.stack(pos_list,   dim=0).float()    # [N, 3]
    rot6d_all = torch.stack(rot6d_list, dim=0).float()    # [N, 6]
    rotmat    = _rotmat_from_ortho6d(rot6d_all, mode=rot6d_mode)  # [N, 3, 3]
    palm_quat = _rotmat_to_quat_wxyz(rotmat)               # [N, 4]

    # 按 energy 升序排列，可选 top-k 截取
    energy_t  = torch.tensor(energy_list, dtype=torch.float32)
    sorted_idx = torch.argsort(energy_t)
    if top_k > 0:
        sorted_idx = sorted_idx[:top_k]

    joints    = joints[sorted_idx].to(device=device)
    palm_pos  = palm_pos[sorted_idx].to(device=device)
    palm_quat = palm_quat[sorted_idx].to(device=device)

    return GraspPriors(joints=joints, palm_pos=palm_pos, palm_quat=palm_quat)
