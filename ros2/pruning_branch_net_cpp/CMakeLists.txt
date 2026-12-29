cmake_minimum_required(VERSION 3.8)
project(pruning_branch_net_cpp)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)

# ONNX Runtime is not a Debian or ROS package. Unpack its release and give the folder:
#   colcon build --cmake-args -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.23.2
# Without it this package is empty, so the rest of the workspace still builds.
set(ONNXRUNTIME_ROOT "" CACHE PATH "Unpacked ONNX Runtime release (include/ and lib/)")
find_path(ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH)
if(NOT ONNXRUNTIME_INCLUDE OR NOT ONNXRUNTIME_LIBRARY)
  message(WARNING "No ONNX Runtime at ONNXRUNTIME_ROOT='${ONNXRUNTIME_ROOT}': pruning_branch_net_cpp is left empty")
  ament_package()
  return()
endif()

find_package(OpenCV REQUIRED COMPONENTS core)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

# The network: plain C++17, no ROS, so it tests without a graph.
add_library(branch_net src/branch_net.cpp)
set_target_properties(branch_net PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(branch_net PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_include_directories(branch_net SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS} PRIVATE ${ONNXRUNTIME_INCLUDE})
target_link_libraries(branch_net ${OpenCV_LIBS} ${ONNXRUNTIME_LIBRARY})

# The same for tools/branch_net_parity.py.
add_library(branch_net_c SHARED src/c_interface.cpp)
target_link_libraries(branch_net_c branch_net)

add_executable(branch_net_node src/branch_net_node.cpp)
target_link_libraries(branch_net_node branch_net)
ament_target_dependencies(branch_net_node rclcpp sensor_msgs)

# ONNX Runtime stays where it was unpacked.
get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)
set_target_properties(branch_net_c branch_net_node PROPERTIES INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}")

install(TARGETS branch_net_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(TARGETS branch_net branch_net_c
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_branch_net test/test_branch_net.cpp)
  target_link_libraries(test_branch_net branch_net)
  target_compile_definitions(test_branch_net PRIVATE
    TINY_MODEL="${CMAKE_CURRENT_SOURCE_DIR}/test/tiny_branch_net.onnx")
endif()

ament_package()
