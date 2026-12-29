cmake_minimum_required(VERSION 3.8)
project(pruning_arm_control)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(controller_interface REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(pruning_sil_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(sensor_msgs REQUIRED)

# What the arm's side does without a command: plain C++17, no ROS, so it is tested without a graph.
add_library(command_watch STATIC src/command_watch.cpp)
set_target_properties(command_watch PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(command_watch PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)

add_library(pruning_arm_control_plugins SHARED src/gated_tool_controller.cpp src/arm_in_memory.cpp)
target_link_libraries(pruning_arm_control_plugins command_watch)
ament_target_dependencies(pruning_arm_control_plugins controller_interface geometry_msgs hardware_interface pluginlib
  pruning_sil_msgs rclcpp rclcpp_lifecycle realtime_tools sensor_msgs)

pluginlib_export_plugin_description_file(controller_interface controllers.xml)
pluginlib_export_plugin_description_file(hardware_interface hardware.xml)

install(TARGETS pruning_arm_control_plugins LIBRARY DESTINATION lib)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_command_watch test/test_command_watch.cpp)
  target_link_libraries(test_command_watch command_watch)
endif()

ament_package()
