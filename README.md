# lkw_grasp

`lkw_grasp` 是 WUJI 灵巧手视觉抓取项目的独立工作区。

这个工作区不是完整的 IsaacLab 源码库，也不是完整的 GenDexGrasp 镜像。IsaacLab 仍然作为仿真和强化学习训练运行环境；GenDexGrasp 作为独立 Conda 环境下的视觉抓取生成模块。两者之间的交接产物是明确的：GenDexGrasp 生成 `tra-*.pt` 抓取先验文件，IsaacLab 任务在训练时读取这些先验。

## 当前范围

已包含：

```text
source/lkw_grasp/                         # IsaacLab 外部扩展包
source/lkw_grasp/lkw_grasp/assets/models/ # IsaacLab 使用的 WUJI 手和物体资产
source/lkw_grasp/lkw_grasp/tasks/direct/wuji_visual_grasp/
vision/gendexgrasp/                       # 精简后的 WUJI GenDexGrasp 链路
scripts/                                  # 部署、训练、回放、视觉链路脚本
docs/                                     # 迁移记录和视觉链路说明
```

未包含：

```text
完整 IsaacLab 源码树
完整 44G GenDexGrasp 实验和数据目录
GenDexGrasp 中与当前项目无关的其他机器人手、日志、数据集和旧实验
ROS2 部署工作区
```

ROS2 部署接口单独放在：

```text
/home/lkw/桌面/wuji_ros2_ws
```

## 任务名称

```text
Lkw-Wuji-Visual-Grasp-Direct-v0
Lkw-Wuji-Visual-Grasp-NoObject-Direct-v0
```

旧的 `allegro_visual_grasp` 命名已经从这个工作区移除，因为当前机器人是 WUJI 手，不是 Allegro 手。

## 运行环境边界

运行时使用两个独立环境：

```text
IsaacLab Docker 容器  -> 强化学习任务训练和回放
GenDexGrasp Conda 环境 -> 视觉接触图生成和抓取先验生成
```

训练脚本会把当前工作区部署到 Docker 容器内：

```text
/workspace/lkw_grasp
```

然后从 IsaacLab 运行仓库启动训练：

```text
/workspace/isaaclab
```

脚本会设置的关键运行变量：

```text
PYTHONPATH=/workspace/lkw_grasp/source/lkw_grasp
WUJI_ASSET_ROOT=/workspace/lkw_grasp/source/lkw_grasp/lkw_grasp/assets
```

## 新电脑 / 新设备恢复清单

换电脑后，这个工作区可以继续作为项目源代码使用，但新机器必须先准备外部运行环境。推荐按下面顺序恢复：

1. 准备 Linux + NVIDIA 驱动 + Docker

   IsaacLab 训练依赖 GPU 和 Isaac Sim/IsaacLab Docker 环境。新机器需要能正常运行 NVIDIA Docker，并能在容器内访问 GPU。

2. 准备 IsaacLab Docker 运行仓库

   当前 wrapper 默认假设：

   ```text
   Docker 容器名: isaac-lab
   IsaacLab 运行仓库: /workspace/isaaclab
   IsaacLab 启动脚本: /workspace/isaaclab/isaaclab.sh
   ```

   如果新机器容器名不同，可以通过环境变量覆盖：

   ```bash
   CONTAINER=<你的容器名> ./scripts/train_in_docker.sh --num_envs 1 --max_iterations 1 --headless
   ```

   如果容器内工作区路径不同，可以覆盖：

   ```bash
   CONTAINER_WS=/workspace/lkw_grasp ./scripts/train_in_docker.sh --num_envs 1 --max_iterations 1 --headless
   ```

   注意：`/workspace/isaaclab` 目前写在 `scripts/train_in_docker.sh` 和 `scripts/play_in_docker.sh` 中。新机器的 IsaacLab 运行仓库最好保持这个路径，迁移成本最低。

3. 拷贝或克隆当前 `lkw_grasp` 工作区

   README 中出现的 `/home/lkw/桌面/lkw_grasp` 是当前机器路径。换电脑后只需要进入新的工作区根目录即可，脚本会自动识别自身所在路径：

   ```bash
   cd <你的 lkw_grasp 工作区>
   ```

4. 验证 IsaacLab 任务能被注册

   ```bash
   ./scripts/deploy_to_container.sh
   ./scripts/shell_in_docker.sh /workspace/isaaclab/isaaclab.sh -p /workspace/lkw_grasp/scripts/list_envs.py
   ```

   期望能看到：

   ```text
   Lkw-Wuji-Visual-Grasp-Direct-v0
   Lkw-Wuji-Visual-Grasp-NoObject-Direct-v0
   ```

5. 创建 GenDexGrasp Conda 环境

   ```bash
   ./scripts/gendexgrasp_setup_env.sh
   conda activate gendexgrasp
   ```

   这个脚本会根据 `vision/gendexgrasp/environment.yml` 创建环境，并安装本工作区内的 modified `pytorch_kinematics`。

6. 跑最小视觉链路 smoke test

   ```bash
   GENDEX_NUM_SAMPLES=1 GENDEX_MAX_ITER=2 GENDEX_NUM_PARTICLES=2 ./scripts/gendex_water_pipeline.sh
   ```

7. 导出视觉 prior 并跑 IsaacLab smoke training

   ```bash
   python scripts/export_gendex_priors.py --top_k 1
   WUJI_GRASP_QTRA_PRIOR_SET=gendex_water_sldasm_v2 \
     ./scripts/train_in_docker.sh --num_envs 1 --max_iterations 1 --headless
   ```

完成以上步骤后，新机器上的视觉生成链路和 IsaacLab 训练链路就恢复到了当前工作区的可继续开发状态。

## 快速验证：IsaacLab 训练链路

```bash
cd /home/lkw/桌面/lkw_grasp
./scripts/train_in_docker.sh --num_envs 1 --max_iterations 1 --headless
```

常用 IsaacLab 命令：

```bash
./scripts/deploy_to_container.sh
./scripts/shell_in_docker.sh /workspace/isaaclab/isaaclab.sh -p /workspace/lkw_grasp/scripts/list_envs.py
./scripts/play_in_docker.sh --checkpoint /workspace/isaaclab/logs/rsl_rl/wuji_visual_grasp/<run>/model_1000.pt
```

## 快速验证：GenDexGrasp 视觉链路

精简后的视觉链路位于：

```text
vision/gendexgrasp/
```

它保留的是当前 WUJI 项目需要的完整链路：

```text
物体 mesh -> CVAE 接触图 -> WUJI AdamGrasp 优化 -> tra-*.pt 抓取先验
```

准备 Conda 环境：

```bash
cd /home/lkw/桌面/lkw_grasp
./scripts/gendexgrasp_setup_env.sh
conda activate gendexgrasp
```

短 smoke test：

```bash
GENDEX_NUM_SAMPLES=1 GENDEX_MAX_ITER=2 GENDEX_NUM_PARTICLES=2 ./scripts/gendex_water_pipeline.sh
```

默认 water 物体完整生成：

```bash
./scripts/gendex_water_pipeline.sh
```

视觉链路的详细说明在：

```text
docs/VISION_GENDEXGRASP.md
```

## 导出视觉先验给 IsaacLab

GenDexGrasp 生成抓取轨迹后，导出 energy 最低的若干条先验：

```bash
python scripts/export_gendex_priors.py --top_k 8
```

默认导出目录：

```text
source/lkw_grasp/lkw_grasp/tasks/direct/wuji_visual_grasp/prior_tra/gendex_water_sldasm_v2/
```

使用这组导出的先验启动训练：

```bash
WUJI_GRASP_QTRA_PRIOR_SET=gendex_water_sldasm_v2 \
  ./scripts/train_in_docker.sh --num_envs 1 --max_iterations 1 --headless
```

`WUJI_GRASP_QTRA_PRIOR_SET` 会被 Docker wrapper 转换成容器内对应的 prior 目录。也可以直接用 `WUJI_GRASP_QTRA_PRIOR_DIR` 指定 prior 路径。

## 后续主要替换接口

强化学习策略和训练任务：

```text
source/lkw_grasp/lkw_grasp/tasks/direct/wuji_visual_grasp/
scripts/rsl_rl/
```

视觉抓取生成模块：

```text
vision/gendexgrasp/tools/inf_cvae_single_object.py
vision/gendexgrasp/run_grasp_gen.py
vision/gendexgrasp/ckpts/SqrtFullRobots/weights/pointnet_cvae_model.pth
```

视觉生成到训练先验的交接产物：

```text
vision/gendexgrasp/logs_gen/.../tra_dir/tra-ycb+water_sldasm_v2_repo_centered-*.pt
source/lkw_grasp/lkw_grasp/tasks/direct/wuji_visual_grasp/prior_tra/
```

IsaacLab 任务里的策略 action 约定：

```text
26 维 action = 前 6 维手掌/root delta 控制 + 后 20 维 WUJI 手指关节控制
```

ROS2 部署时的接口约定：

```text
发布 right_hand_body_link 的绝对 palm pose goal，并表达在规划器约定的坐标系下
```

## 已验证的 smoke test

当前打包链路已经用以下命令做过最小验证：

```bash
conda run -n gendexgrasp python -c "import torch, trimesh, plotly, pytorch_kinematics"
GENDEX_NUM_SAMPLES=1 GENDEX_MAX_ITER=1 GENDEX_NUM_PARTICLES=1 ./scripts/gendex_water_pipeline.sh
python scripts/export_gendex_priors.py --top_k 1
WUJI_GRASP_QTRA_PRIOR_SET=gendex_water_sldasm_v2 ./scripts/train_in_docker.sh --num_envs 1 --max_iterations 1 --headless
```

注意：smoke test 生成的 prior 只用于验证文件和运行链路。正式训练前，需要用更大的 `GENDEX_NUM_SAMPLES`、`GENDEX_MAX_ITER` 和 `GENDEX_NUM_PARTICLES` 重新生成高质量先验。
