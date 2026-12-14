cmake_minimum_required(VERSION 3.8)
project(gc_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(action_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/MatchContext.msg"
  "msg/McuStatus.msg"
  "msg/DeliveryResult.msg"
  "msg/OpenMVResult.msg"
  "msg/OpenMVVerifyRequest.msg"
  "srv/SetMatchContext.srv"
  "srv/SetChassisMode.srv"
  "srv/ConfirmPlacement.srv"
  "action/ExecuteMcuAction.action"
  "action/DeliverCargo.action"
  DEPENDENCIES std_msgs builtin_interfaces action_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
