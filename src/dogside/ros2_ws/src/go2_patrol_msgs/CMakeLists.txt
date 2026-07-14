cmake_minimum_required(VERSION 3.8)
project(go2_patrol_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Detection2D.msg"
  "msg/DetectionArray.msg"
  "msg/PatrolTaskStatus.msg"
  "msg/TelemetryReport.msg"
  "msg/Waypoint.msg"
  "msg/DogHealth.msg"
  "msg/GaitCommand.msg"
  "msg/Target3D.msg"
  "msg/Target3DArray.msg"
  "msg/TrackingCommand.msg"
  "action/FollowPatrolWaypoints.action"
  "srv/GaitControl.srv"
  DEPENDENCIES std_msgs geometry_msgs sensor_msgs
)

ament_package()
