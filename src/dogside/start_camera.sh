#!/bin/bash
source /opt/ros/humble/setup.bash
source /home/whale/sofeware/go2-patrol-system/simulation/cyclonedds_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=0
export CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="ens33" priority="default" multicast="default" /></Interfaces></General></Domain></CycloneDDS>'
# Ensure user-installed packages are findable (aiohttp, opencv, etc.)
export PYTHONPATH="/home/whale/.local/lib/python3.10/site-packages:${PYTHONPATH}"
exec python3 "$(dirname "$0")/camera_streamer.py" "$@"
