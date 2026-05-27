import argparse
import json
import sys
from pathlib import Path

import plotly.graph_objects as go
import torch
import torch.nn as nn
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.set_seed import set_global_seed
from utils.visualize_plotly import plot_mesh_from_name, plot_point_cloud_cmap


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--object_name", default="ycb+water_sldasm_v2_repo_centered", type=str)
    parser.add_argument("--dataset", default="SqrtFullRobots", type=str)
    parser.add_argument("--dataset_id", default="sharp_lift_water_sldasm_v2_repo", type=str)
    parser.add_argument("--s_model", default="PointNetCVAE_SqrtFullRobots", type=str)
    parser.add_argument("--domain", default="ood", choices=["ood", "id"], type=str)
    parser.add_argument("--num_samples", default=16, type=int)
    parser.add_argument("--pre_process", default="sharp_lift", choices=["sharp_lift", "identity"], type=str)
    parser.add_argument("--write_vis", action="store_true")
    return parser.parse_args()


def pre_process_sharp_lift(contact_map):
    gap_th = min(contact_map.max().item(), 0.5)
    contact_map[contact_map > 0.4] += 1 - gap_th
    return torch.clamp_max(contact_map, 1.0)


def identity(contact_map):
    return contact_map


def load_model(model_name, device):
    if model_name != "PointNetCVAE_SqrtFullRobots":
        raise NotImplementedError(f"Unsupported model for this helper: {model_name}")

    model_basedir = REPO_ROOT / "ckpts/SqrtFullRobots"
    from utils_model.PointNetCVAE import PointNetCVAE

    model: nn.Module = PointNetCVAE(
        latent_size=128,
        encoder_layers_size=[4, 64, 128, 512],
        decoder_global_feat_size=512,
        decoder_pointwise_layers_size=[3, 64, 64],
        decoder_global_layers_size=[64, 128, 512],
        decoder_decoder_layers_size=[64 + 512 + 128, 512, 64, 64, 1],
    )
    state = torch.load(model_basedir / "weights/pointnet_cvae_model.pth", map_location=device)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


def object_mesh_path(object_name):
    dataset, name = object_name.split("+", 1)
    return REPO_ROOT / "data/object" / dataset / name / f"{name}.stl"


def write_split(dataset_dir, domain, object_name):
    split_path = dataset_dir / "split_train_validate_objects.json"
    split = {"train": [], "validate": []}
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
    key = "validate" if domain == "ood" else "train"
    split.setdefault("train", [])
    split.setdefault("validate", [])
    if object_name not in split[key]:
        split[key].append(object_name)
    split_path.write_text(json.dumps(split, indent=4) + "\n", encoding="utf-8")


def main():
    args = get_parser()
    set_global_seed(seed=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.s_model, device)

    preprocess = {
        "sharp_lift": pre_process_sharp_lift,
        "identity": identity,
    }[args.pre_process]

    dataset_dir = REPO_ROOT / "dataset/CMapInfSet" / args.dataset / args.dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)
    write_split(dataset_dir, args.domain, args.object_name)

    mesh = trimesh.load(object_mesh_path(args.object_name), force="mesh", process=True)
    samples = []
    vis_dir = dataset_dir / "vis_cvae"
    if args.write_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for i_sample in range(args.num_samples):
            points_np, face_indices = trimesh.sample.sample_surface(mesh=mesh, count=2048)
            normals_np = mesh.face_normals[face_indices]
            points = torch.tensor(points_np, dtype=torch.float32, device=device)
            normals = torch.tensor(normals_np, dtype=torch.float32, device=device)
            object_point_cloud = torch.cat([points, normals], dim=1)

            z_latent_code = torch.randn(1, model.latent_size, device=device).float()
            contact_map_value = model.inference(object_point_cloud[:, :3].unsqueeze(0), z_latent_code).squeeze(0)
            contact_map_value = preprocess(contact_map_value.detach().cpu().unsqueeze(1))

            samples.append(
                {
                    "object_name": args.object_name,
                    "i_sample": i_sample,
                    "object_point_cloud": object_point_cloud.detach().cpu(),
                    "contact_map_value": contact_map_value.detach().cpu(),
                }
            )

            if args.write_vis:
                contact_map_goal = torch.cat([object_point_cloud.detach().cpu(), contact_map_value], dim=1)
                vis_data = [
                    plot_point_cloud_cmap(
                        contact_map_goal[:, :3].numpy(),
                        contact_map_goal[:, 6].numpy(),
                    ),
                    plot_mesh_from_name(args.object_name),
                ]
                fig = go.Figure(data=vis_data)
                fig.write_html(vis_dir / f"{args.domain}-{args.object_name}-{i_sample}.html")

    cmap_path = dataset_dir / f"cmap_{args.domain}.pt"
    torch.save(samples, cmap_path)

    print(f"device: {device}")
    print(f"wrote: {cmap_path}")
    print(f"samples: {len(samples)}")
    print(f"object_point_cloud shape: {samples[0]['object_point_cloud'].shape}")
    print(f"contact_map_value shape: {samples[0]['contact_map_value'].shape}")


if __name__ == "__main__":
    main()
