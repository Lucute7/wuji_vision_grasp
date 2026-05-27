"""
过滤 run_grasp_gen.py 生成的抓取结果，输出可直接用于训练的干净数据集。

用法示例:
  # 过滤单个目录
  python filter_grasps.py \
      --tra_dirs logs_gen/SqrtFullRobots-sharp_lift/id-WUJI-all_objects/align_dist/tra_dir \
      --output grasp_db/WUJI_id_filtered \

  # 合并 id + ood 一起过滤
  python filter_grasps.py \
      --tra_dirs \
          logs_gen/SqrtFullRobots-sharp_lift/id-WUJI-all_objects/align_dist/tra_dir \
          logs_gen/SqrtFullRobots-sharp_lift/ood-WUJI-all_objects/align_dist/tra_dir \
      --output grasp_db/WUJI_all_filtered \
      --energy_thresh 0.5 \
      --table_filter \
      --top_k_per_object 5
"""
import argparse
import glob
import os
import json
from collections import defaultdict

import torch

from utils.rot6d import robust_compute_rotation_matrix_from_ortho6d


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tra_dirs', nargs='+', required=True,
                        help='一个或多个 tra_dir 路径')
    parser.add_argument('--output', type=str, required=True,
                        help='输出目录路径，每个姿态保存为单独 .pt 文件')
    parser.add_argument('--energy_thresh', type=float, default=0.5,
                        help='能量阈值，超过则丢弃（默认 0.5）')
    parser.add_argument('--table_filter', action='store_true',
                        help='过滤从下往上的抓取姿态（桌面场景）')
    parser.add_argument('--z_dot_thresh', type=float, default=0.4,
                        help='掌心朝上分量阈值，超过则视为底部抓取（默认 0.4）')
    parser.add_argument('--top_k_per_object', type=int, default=0,
                        help='每个物体最多保留 k 个，0 表示不限制')
    parser.add_argument('--object_name', type=str, default=None,
                        help='只处理指定物体，如 contactdb+water_bottle（默认处理全部）')
    return parser.parse_args()


def is_bottom_up_grasp(q, z_dot_thresh=0.4):
    """判断掌心是否朝上（从下往上抓）。WUJI 掌心朝向局部 [0,-1,0]。"""
    rot6d = q[3:9].unsqueeze(0)
    R = robust_compute_rotation_matrix_from_ortho6d(rot6d)[0]
    palm_world = R @ torch.tensor([0., -1., 0.])
    return palm_world[2].item() > z_dot_thresh


def collect_from_dir(tra_dir, energy_thresh, table_filter, z_dot_thresh, object_name=None):
    stats = {'total': 0, 'energy': 0, 'table': 0, 'kept': 0}
    candidates = []
    pattern = f'tra-{object_name}-*.pt' if object_name else '*.pt'
    for fpath in sorted(glob.glob(os.path.join(tra_dir, pattern))):
        record = torch.load(fpath, map_location='cpu')
        energy = record['energy']       # [32]
        q_tra = record['q_tra']         # [32, 1, 29]
        best_idx = int(energy.argmin())
        best_energy = float(energy[best_idx])
        best_q = q_tra[best_idx, 0, :]  # [29]
        stats['total'] += 1

        if best_energy > energy_thresh:
            stats['energy'] += 1
            continue

        if table_filter and is_bottom_up_grasp(best_q, z_dot_thresh):
            stats['table'] += 1
            continue

        stats['kept'] += 1
        candidates.append({
            'object_name': record['object_name'],
            'i_sample':    record['i_sample'],
            'energy':      best_energy,
            'q':           best_q,              # [29] translation+rot6d+joints
            'joint_angles': best_q[9:],         # [20] 关节角，单位弧度
        })
    return candidates, stats


def main():
    args = get_parser()

    all_candidates = []
    total_stats = {'total': 0, 'energy': 0, 'table': 0, 'kept': 0}

    for tra_dir in args.tra_dirs:
        print(f'\n处理: {tra_dir}')
        cands, stats = collect_from_dir(
            tra_dir, args.energy_thresh, args.table_filter, args.z_dot_thresh, args.object_name)
        for k in total_stats:
            total_stats[k] += stats[k]
        print(f'  总计 {stats["total"]} | energy过滤 {stats["energy"]} '
              f'| 桌面过滤 {stats["table"]} | 保留 {stats["kept"]}')
        all_candidates.extend(cands)

    print(f'\n合并后共 {len(all_candidates)} 个候选')

    # 按物体分组，每个物体限制 top_k
    by_object = defaultdict(list)
    for c in all_candidates:
        by_object[c['object_name']].append(c)

    final = []
    for obj, cands in sorted(by_object.items()):
        cands.sort(key=lambda x: x['energy'])
        if args.top_k_per_object > 0:
            cands = cands[:args.top_k_per_object]
        final.extend(cands)
        print(f'  {obj}: {len(cands)} 个 | '
              f'energy [{cands[0]["energy"]:.4f} ~ {cands[-1]["energy"]:.4f}]')

    print(f'\n最终保留 {len(final)} 条记录')

    # 每条记录保存为单独文件，文件名: <object_name>_rank<k>.pt
    out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)

    # 按物体名中的 + 替换为 _ 避免路径问题
    saved = 0
    for obj, cands in sorted(by_object.items()):
        cands.sort(key=lambda x: x['energy'])
        if args.top_k_per_object > 0:
            cands = cands[:args.top_k_per_object]
        obj_safe = obj.replace('+', '_')
        for rank, c in enumerate(cands):
            fname = f'{obj_safe}_rank{rank+1:02d}_e{c["energy"]:.4f}.pt'
            torch.save(c, os.path.join(out_dir, fname))
            saved += 1

    print(f'已保存 {saved} 个文件到: {out_dir}')
    print(f'物体数: {len(by_object)} | 抓取总数: {saved}')


if __name__ == '__main__':
    main()
