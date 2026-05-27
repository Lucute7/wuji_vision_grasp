import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

# -------------------------
# Argument parser
# -------------------------
parser = argparse.ArgumentParser(description="Convert Nongfu bottle STL(mm) to USD(m) using Isaac Lab MeshConverter.")

parser.add_argument(
    "--input",
    type=str,
    default="models/object/bottle/NFSQID - NFSQPID-1.STL",
    help="Input STL path. Your STL is in mm.",
)
parser.add_argument(
    "--output",
    type=str,
    default="models/object/bottle/nongfu_bottle.usd",
    help="Output USD path.",
)
parser.add_argument(
    "--mass",
    type=float,
    default=0.57,
    help="Object mass in kg. 0.57 kg is roughly a full 550ml bottle.",
)
parser.add_argument(
    "--scale",
    type=float,
    default=0.001,
    help="Mesh scale. Use 0.001 for mm -> m.",
)
parser.add_argument(
    "--collision",
    type=str,
    default="convexHull",
    choices=["convexHull", "convexDecomposition"],
    help="Collision approximation. Start with convexHull for stability.",
)

# Add Isaac Lab app launcher args, such as --headless
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch Isaac Sim / Isaac Lab app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Import after AppLauncher
from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
from isaaclab.sim.schemas.schemas_cfg import (
    MassPropertiesCfg,
    RigidBodyPropertiesCfg,
    CollisionPropertiesCfg,
    ConvexHullPropertiesCfg,
    ConvexDecompositionPropertiesCfg,
)


def main():
    input_path = Path(args_cli.input).expanduser().resolve()
    output_path = Path(args_cli.output).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input STL not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args_cli.collision == "convexHull":
        mesh_collision_props = ConvexHullPropertiesCfg(
            hull_vertex_limit=64,
            min_thickness=0.001,
        )
    else:
        mesh_collision_props = ConvexDecompositionPropertiesCfg(
            hull_vertex_limit=64,
            max_convex_hulls=32,
            min_thickness=0.001,
        )

    cfg = MeshConverterCfg(
        asset_path=str(input_path),
        usd_dir=str(output_path.parent),
        usd_file_name=output_path.name,

        # Always overwrite old USD
        force_usd_conversion=True,

        # Good for many parallel envs
        make_instanceable=True,

        # Your STL is in mm, Isaac uses meters
        scale=(args_cli.scale, args_cli.scale, args_cli.scale),

        # Keep original orientation
        translation=(0.0, 0.0, 0.0),
        rotation=(1.0, 0.0, 0.0, 0.0),

        # Physics properties
        mass_props=MassPropertiesCfg(
            mass=args_cli.mass,
        ),
        rigid_props=RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            kinematic_enabled=False,
            disable_gravity=False,

            # Safer contact settings for dexterous grasping
            max_depenetration_velocity=0.5,
            max_contact_impulse=5.0,
            max_linear_velocity=5.0,
            max_angular_velocity=20.0,

            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
        collision_props=CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=0.005,
            rest_offset=0.0,
        ),
        mesh_collision_props=mesh_collision_props,
    )

    converter = MeshConverter(cfg)

    print("\nDone.")
    print("Input STL:")
    print(input_path)
    print("\nOutput USD:")
    print(converter.usd_path)
    print("\nScale:")
    print(args_cli.scale)
    print("\nMass:")
    print(args_cli.mass)
    print("\nCollision:")
    print(args_cli.collision)


if __name__ == "__main__":
    main()
    simulation_app.close()
