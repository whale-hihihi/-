from glob import glob
import os

from setuptools import find_packages, setup

package_name = "go2_lidar_intrusion"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="GO2 Patrol Team",
    maintainer_email="dev@example.com",
    description="LiDAR 防区入侵检测 — 聚类+跟踪+围栏判定",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "intrusion_detector = go2_lidar_intrusion.intrusion_detector_node:main",
        ],
    },
)
