"""Independent Open3D subscriber (same filesystem as reconstruction)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("topic", default_value="/stereo/textured_mesh"),
        DeclareLaunchArgument("world_axis_size", default_value="0.5",
                              description="World-origin axis length in metres"),
        Node(package="stereo_recon", executable="TexturedMeshViewer.py",
             name="stereo_textured_mesh_viewer", output="screen",
             parameters=[{
                 "topic": LaunchConfiguration("topic"),
                 "world_axis_size": ParameterValue(
                     LaunchConfiguration("world_axis_size"), value_type=float),
             }]),
    ])
