import json
from pathlib import Path

from utils_model.HandModel import HandModel


_REPO_ROOT = Path(__file__).resolve().parents[1]


def get_handmodel(robot, batch_size, device, hand_scale=1.):
    meta_path = _REPO_ROOT / "data/urdf/urdf_assets_meta.json"
    urdf_assets_meta = json.loads(meta_path.read_text())
    urdf_path = _REPO_ROOT / urdf_assets_meta['urdf_path'][robot]
    meshes_path = _REPO_ROOT / urdf_assets_meta['meshes_path'][robot]
    hand_model = HandModel(robot, str(urdf_path), str(meshes_path), batch_size=batch_size, device=device, hand_scale=hand_scale)
    return hand_model


if __name__ == '__main__':
    import torch
    from utils.visualize_plotly import plot_point_cloud
    from plotly import graph_objects as go
    # robot_name = 'shadowhand'  # shadowhand dof #24
    robot_name = 'WUJI'
    init_opt_q = torch.zeros(1, 9 + 20, device='cuda')
    init_opt_q[:, :3] = torch.tensor([0.2, 0.02, -0.3], device='cuda')
    init_opt_q[:, 3:9] = torch.tensor([1., 0., 0., 0., 0., 1.], device='cuda')

    hand_model = get_handmodel(robot_name, 1, 'cuda', 1.)
    init_opt_q[:, 9:].copy_(hand_model.revolute_joints_q_lower.repeat(1, 1))
    surface_points, surface_normals = hand_model.get_surface_points_and_normals(q=init_opt_q)

    # plot hand mesh and surface points + normals
    vis_data = hand_model.get_plotly_data(q=init_opt_q, color='pink')
    vis_data.append(plot_point_cloud(pts=surface_points.cpu().squeeze(0), color='red'))
    for i in range(10):
        vis_data.append(plot_point_cloud(pts=(surface_points + 0.001 * i * surface_normals).cpu().squeeze(0), color='blue'))

    fig = go.Figure(data=vis_data)
    fig.show()
