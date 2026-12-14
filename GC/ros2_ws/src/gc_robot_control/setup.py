from setuptools import setup

package_name = "gc_robot_control"

setup(
    name=package_name,
    version="0.2.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/rescue.launch.py"]),
        ("share/" + package_name + "/config", ["../../../config/mission.yaml", "../../../config/navigation.yaml", "../../../config/vision.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="GC Rescue Team",
    maintainer_email="robot@example.invalid",
    description="ROS 2 control adapters for the rescue robot",
    license="Proprietary",
    entry_points={"console_scripts": [
        "gc_mcu_bridge=gc_robot_control.mcu_bridge:main",
        "gc_chassis_manager=gc_robot_control.chassis_manager_node:main",
        "gc_navigation_context=gc_robot_control.navigation_context:main",
        "gc_vision=gc_robot_control.vision_node:main",
        "gc_mission=gc_robot_control.mission_node:main",
    ]},
)
