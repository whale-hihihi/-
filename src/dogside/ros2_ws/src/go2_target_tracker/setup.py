from glob import glob
import os

from setuptools import find_packages, setup

package_name = "go2_target_tracker"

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
    description="目标追踪 + Yaw 自转控制 — LiDAR 3D 方位 → Go2 旋转 + 融合管线",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "target_tracker_node = go2_target_tracker.target_tracker_node:main",
        ],
    },
)
