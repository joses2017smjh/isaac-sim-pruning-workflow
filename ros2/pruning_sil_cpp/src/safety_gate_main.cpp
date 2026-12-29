// The safety gate as a process that works as soon as it runs.
#include "pruning_sil_cpp/safety_gate_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    auto node = pruning_sil_cpp::make_safety_gate_node();
    rclcpp::spin(node);
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("pruning_safety_gate"), "%s", error.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
