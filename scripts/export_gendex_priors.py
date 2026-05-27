#!/usr/bin/env python3
"""Copy the best GenDexGrasp trajectory records into the IsaacLab prior folder."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OBJECT_NAME = "ycb+water_sldasm_v2_repo_centered"
DEFAULT_TRA_DIR = (
    WORKSPACE_ROOT
    / "vision/gendexgrasp/logs_gen/SqrtFullRobots-sharp_lift_water_sldasm_v2_repo"
    / "ood-WUJI-water_sldasm_v2/align_dist/tra_dir"
)
DEFAULT_OUTPUT_DIR = (
    WORKSPACE_ROOT
    / "source/lkw_grasp/lkw_grasp/tasks/direct/wuji_visual_grasp"
    / "prior_tra/gendex_water_sldasm_v2"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tra_dir", type=Path, default=DEFAULT_TRA_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--object_name", default=DEFAULT_OBJECT_NAME)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def min_energy(path: Path) -> float:
    record = torch.load(path, map_location="cpu")
    return float(record["energy"].min())


def main() -> None:
    args = parse_args()
    pattern = f"tra-{args.object_name}-*.pt"
    candidates = sorted(args.tra_dir.glob(pattern), key=min_energy)

    if args.top_k > 0:
        candidates = candidates[: args.top_k]

    if not candidates:
        raise SystemExit(f"No GenDexGrasp trajectory files matched {args.tra_dir / pattern}")

    print(f"selected {len(candidates)} trajectories from: {args.tra_dir}")
    for source in candidates:
        print(f"  {source.name}: energy={min_energy(source):.6f}")

    if args.dry_run:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source in candidates:
        shutil.copy2(source, args.output_dir / source.name)

    print(f"copied to: {args.output_dir}")


if __name__ == "__main__":
    main()
