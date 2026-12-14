from setuptools import setup

package_name = "gc_rescue"

setup(
    name=package_name,
    version="0.2.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="GC Rescue Team",
    maintainer_email="robot@example.invalid",
    description="ROS independent rescue mission logic and protocol code",
    license="Proprietary",
)
