cmake_minimum_required(VERSION 3.8)
project(pruning_tracker_cpp)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  # No fused multiply-add: a sum rounded once instead of twice can order two equal distances differently
  # from the Python reference.
  add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc video)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(pruning_sil_msgs REQUIRED)

# The tracker: plain C++17 and OpenCV, no ROS, so it tests without a graph.
add_library(point_tracker src/point_tracker.cpp src/config_by_name.cpp)
set_target_properties(point_tracker PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(point_tracker PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(point_tracker ${OpenCV_LIBS})
target_include_directories(point_tracker PUBLIC ${OpenCV_INCLUDE_DIRS})

# The same tracker for tools/tracker_parity.py.
add_library(point_tracker_c SHARED src/c_interface.cpp)
target_link_libraries(point_tracker_c point_tracker)

add_executable(point_tracker_node src/point_tracker_node.cpp)
target_link_libraries(point_tracker_node point_tracker)
ament_target_dependencies(point_tracker_node rclcpp geometry_msgs sensor_msgs pruning_sil_msgs)

install(TARGETS point_tracker_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(TARGETS point_tracker point_tracker_c
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_point_tracker test/test_point_tracker.cpp)
  target_link_libraries(test_point_tracker point_tracker)
endif()

ament_package()
