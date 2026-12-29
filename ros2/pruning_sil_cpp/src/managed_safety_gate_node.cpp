// The safety gate as a managed (lifecycle) node.
//
//   unconfigured  nothing is read and nothing is sent
//   inactive      the parameters have been checked; still nothing is read and nothing is sent
//   active        the gate of safety_gate_node.cpp works
//
// Not active means silent, not holding: the gate sends no hold, and the topic it commands on has no sender at all.
// What keeps the arm still is its own side, which stays where it is without a command (ros2/pruning_arm_control).
//
// A gate that has been stopped is not started again. Its holds last for the run, and a new gate would not know them,
// so stopping and starting would be a way around a hold. A new run needs a new process.
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "pruning_sil_cpp/safety_gate_node.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"

namespace pruning_sil_cpp
{
using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;
using rclcpp_lifecycle::State;

class ManagedSafetyGateNode : public rclcpp_lifecycle::LifecycleNode
{
public:
  explicit ManagedSafetyGateNode(rclcpp::Executor & executor)
  : LifecycleNode("pruning_safety_gate_manager"), executor_(executor) {}

private:
  CallbackReturn on_configure(const State &) override
  {
    // Built once only to see whether it can be: with other topics, so that nobody takes it for the gate.
    std::vector<std::string> arguments{"--ros-args", "-r", "__node:=pruning_safety_gate_check"};
    for (const char * topic : {
        "/pruning/gated/command_pose", "/pruning/gated/jaw", "/pruning/safety/decision",
        "/pruning/safety/decision_json"})
    {
      arguments.insert(arguments.end(), {"-r", std::string(topic) + ":=/pruning/unused" + topic});
    }
    try {
      make_safety_gate_node(rclcpp::NodeOptions().arguments(arguments));
    } catch (const std::exception & problem) {
      RCLCPP_ERROR(get_logger(), "not configured: %s", problem.what());
      return CallbackReturn::FAILURE;
    }
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_activate(const State &) override
  {
    if (stopped_) {
      RCLCPP_ERROR(get_logger(), "this gate has been stopped, and its holds would be lost; start a new process");
      return CallbackReturn::FAILURE;
    }
    // Made only now, so that nothing sent before this moment is waiting to be answered.
    gate_ = make_safety_gate_node();
    executor_.add_node(gate_);
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_deactivate(const State &) override {return stop();}
  CallbackReturn on_shutdown(const State &) override {return stop();}
  CallbackReturn on_error(const State &) override {return stop();}
  CallbackReturn on_cleanup(const State &) override {return CallbackReturn::SUCCESS;}

  CallbackReturn stop()
  {
    if (gate_) {
      executor_.remove_node(gate_);
      gate_.reset();
      stopped_ = true;
    }
    return CallbackReturn::SUCCESS;
  }

  rclcpp::Executor & executor_;
  std::shared_ptr<rclcpp::Node> gate_;
  bool stopped_{false};
};

}  // namespace pruning_sil_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::executors::SingleThreadedExecutor executor;
  const auto node = std::make_shared<pruning_sil_cpp::ManagedSafetyGateNode>(executor);
  executor.add_node(node->get_node_base_interface());
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
