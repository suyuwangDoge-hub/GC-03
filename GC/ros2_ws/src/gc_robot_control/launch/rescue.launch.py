from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # 留存的独立 GC 全系统入口，包含扩展串口桥；当前单海康预览不能用此入口。
    # 与现有 G 集成时只运行 gc_hik_camera 和 gc_vision，避免两端同时控制 MCU。
    mission_cfg = PathJoinSubstitution([
        FindPackageShare("gc_robot_control"), "config", "mission.yaml"])
    navigation_cfg = PathJoinSubstitution([
        FindPackageShare("gc_robot_control"), "config", "navigation.yaml"])
    vision_cfg = PathJoinSubstitution([
        FindPackageShare("gc_robot_control"), "config", "vision.yaml"])
    mcu_device = LaunchConfiguration("mcu_device")
    camera_serial = LaunchConfiguration("camera_serial")
    camera_exposure_us = ParameterValue(
        LaunchConfiguration("camera_exposure_us"), value_type=float)
    return LaunchDescription([
        DeclareLaunchArgument("mcu_device", default_value=""),  # 扩展协议固件的稳定串口路径。
        DeclareLaunchArgument("camera_serial", default_value="00J67375798"),  # 相机 SN，避免多机误选。
        DeclareLaunchArgument("camera_exposure_us", default_value="20000"),  # μs；配合提亮，需重新标 HSV。
        Node(package="gc_robot_control", executable="gc_mcu_bridge", name="mcu_bridge",
             parameters=[{"device": mcu_device, "protocol": "aa55_extended"}], output="screen"),
        Node(package="gc_robot_control", executable="gc_chassis_manager", name="chassis_manager",
             output="screen"),
        Node(package="gc_robot_control", executable="gc_navigation_context", name="navigation_context",
             parameters=[{"config_path": navigation_cfg}], output="screen"),
        Node(package="gc_hik_camera", executable="gc_hik_camera", name="hik_camera",
             parameters=[{"serial_number": camera_serial,
                          "exposure_us": camera_exposure_us}],
             output="screen"),
        Node(package="gc_robot_control", executable="gc_vision", name="material_vision",
             parameters=[{"vision_config": vision_cfg}],
             output="screen"),
        Node(package="gc_robot_control", executable="gc_mission", name="rescue_mission",
             parameters=[{"mission_config": mission_cfg, "navigation_config": navigation_cfg,
                          "vision_config": vision_cfg}],
             output="screen"),
    ])
