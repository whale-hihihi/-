cmake_minimum_required(VERSION 3.8)
project(go2_nav_bringup)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  launch
  config
  DESTINATION share/${PROJECT_NAME}/
)

install(PROGRAMS
  scripts/odom_to_tf.py
  scripts/cmd_vel_bridge.py
  DESTINATION lib/${PROJECT_NAME}/
)

ament_package()
