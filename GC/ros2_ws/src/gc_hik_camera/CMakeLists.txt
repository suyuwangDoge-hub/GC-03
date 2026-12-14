cmake_minimum_required(VERSION 3.8)
project(gc_hik_camera)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

find_path(MVS_INCLUDE_DIR MvCameraControl.h
  HINTS "$ENV{MVS_ROOT}" "$ENV{MVS_ROOT}/include" /opt/MVS/include
  PATH_SUFFIXES include)
find_library(MVS_LIBRARY NAMES MvCameraControl
  HINTS "$ENV{MVS_ROOT}" "$ENV{MVS_ROOT}/lib" /opt/MVS/lib /opt/MVS/lib/aarch64
  PATH_SUFFIXES lib lib/aarch64 lib/64)
if(NOT MVS_INCLUDE_DIR OR NOT MVS_LIBRARY)
  message(FATAL_ERROR "Hikrobot MVS SDK missing. Install the matching Linux SDK and set MVS_ROOT.")
endif()

add_executable(gc_hik_camera src/hik_camera_node.cpp)
target_compile_features(gc_hik_camera PUBLIC cxx_std_14)
target_include_directories(gc_hik_camera PRIVATE ${MVS_INCLUDE_DIR})
target_link_libraries(gc_hik_camera ${MVS_LIBRARY})
ament_target_dependencies(gc_hik_camera rclcpp sensor_msgs std_msgs)
install(TARGETS gc_hik_camera DESTINATION lib/${PROJECT_NAME})
ament_package()
