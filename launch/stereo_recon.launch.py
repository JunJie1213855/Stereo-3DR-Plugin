"""Standalone reconstruction: one YAML contains topics, calibration and algorithms."""
from pathlib import Path
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def launch_nodes(context):
    config = Path(LaunchConfiguration("config_file").perform(context)).expanduser().resolve()
    with config.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)["stereo_reconstruction"]["ros__parameters"]
    nodes = [Node(package="stereo_recon", executable="stereo_reconstruction_node",
                  name="stereo_reconstruction", output="screen", parameters=[str(config)])]
    # if LaunchConfiguration("viewer").perform(context).lower() == "true":
    #     nodes.append(Node(package="stereo_recon", executable="TexturedMeshViewer.py",
    #                       name="stereo_textured_mesh_viewer", output="screen"))
    if LaunchConfiguration("rviz").perform(context).lower() == "true":
        from ament_index_python.packages import get_package_share_directory
        nodes.append(Node(package="rviz2", executable="rviz2", output="screen",
            arguments=["-d", str(Path(get_package_share_directory("stereo_recon")) /
                                  "rviz/rviz_stereo_reconstruction.rviz"),
                       "-f", settings["frames"]["world"]],
            parameters=[{"use_sim_time": settings.get("use_sim_time", False)}]))
    return nodes

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config_file", default_value=PathJoinSubstitution(
            [FindPackageShare("stereo_recon"), "config", "stereo_recon.yaml"])),
        DeclareLaunchArgument("rviz", default_value="false"),
        # DeclareLaunchArgument("viewer", default_value="false"),
        OpaqueFunction(function=launch_nodes),
    ])
