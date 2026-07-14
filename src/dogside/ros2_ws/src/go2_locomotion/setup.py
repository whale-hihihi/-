import os
from glob import glob

from setuptools import find_packages, setup

package_name = "go2_locomotion"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="GO2 Patrol Team",
    maintainer_email="dev@example.com",
    description="GO2 gait controller - bridges cmd_vel to Unitree SportClient",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "gait_controller = go2_gait_controller.gait_controller:main",
        ],
    },
)
