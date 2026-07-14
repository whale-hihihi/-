# Copyright (c) 2024, RoboVerse community
# SPDX-License-Identifier: BSD-3-Clause

"""Setup script for the go2_dynamic_detector ament_python package."""

import os
from glob import glob
from setuptools import setup

package_name = 'go2_dynamic_detector'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        # Register the package with the ament index so it can be found.
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Install launch and config files so launch.py / rviz can load them.
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*launch.[pxy][yma]*')),
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml') + glob('config/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='go2-dev',
    maintainer_email='go2-dev@example.com',
    description=(
        'Detects dynamic points/objects from the Go2 LiDAR point cloud via '
        'voxel occupancy differencing and DBSCAN clustering.'
    ),
    license='BSD-3-Clause',
    entry_points={
        'console_scripts': [
            'dynamic_detector_node = '
            'go2_dynamic_detector.dynamic_detector_node:main',
        ],
    },
)
