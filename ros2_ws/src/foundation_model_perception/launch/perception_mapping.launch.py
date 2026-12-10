"""Launch perception -> semantic mapping -> traversability costmap.

ros2 launch foundation_model_perception perception_mapping.launch.py \
    rgb:=/camera/color/image_raw depth:=/camera/aligned_depth_to_color/image_raw \
    info:=/camera/color/camera_info
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    rgb, depth, info = (LaunchConfiguration(n) for n in ("rgb", "depth", "info"))
    return LaunchDescription([
        DeclareLaunchArgument("rgb", default_value="/camera/color/image_raw"),
        DeclareLaunchArgument("depth", default_value="/camera/aligned_depth_to_color/image_raw"),
        DeclareLaunchArgument("info", default_value="/camera/color/camera_info"),
        Node(package="foundation_model_perception", executable="perception_node", name="foundation_model_perception",
             remappings=[("rgb/image", rgb), ("depth/image", depth), ("rgb/camera_info", info)],
             parameters=[{"device": "cuda", "cloud_stride": 4}]),
        Node(package="semantic_mapping", executable="semantic_mapping_node", name="semantic_mapping",
             remappings=[("semantic_cloud", "/foundation_model_perception/semantic_cloud")],
             parameters=[{"resolution": 0.10, "fusion_rule": "bayesian"}]),
        Node(package="traversability_mapping", executable="traversability_node", name="traversability_mapping",
             remappings=[("semantic_mapping/class_probs", "/semantic_mapping/class_probs")]),
    ])
