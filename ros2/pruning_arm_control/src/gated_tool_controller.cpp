// The arm's side of the gate as a ros2_control controller: gated commands in, tool pose and jaw out, every update.
//
// It is the only sender to the arm. What it does without a command is in command_watch.hpp. The gate sends the pose
// and the jaw as two messages with one stamp; a command counts when both are there, so half a command is no command.
//
// With stop_at_the_arm, which is on unless a file says otherwise, it also listens to the operator's hold and to the
// gate's decision itself, and stops where the arm is in that update. Without it a hold is a pose the gate sends: where
// the arm was when the judged bundle was measured.
//
// The tool's pose is commanded directly, as seven numbers. That is not one of ros2_control's usual joint interfaces:
// on a real arm a Cartesian controller or the driver's inverse kinematics has to stand between this and the joints.
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "pruning_arm_control/command_watch.hpp"
#include "pruning_sil_msgs/msg/arm_status.hpp"
#include "pruning_sil_msgs/msg/operator_hold.hpp"
#include "pruning_sil_msgs/msg/safety_decision.hpp"
#include "realtime_tools/realtime_buffer.h"
#include "realtime_tools/realtime_publisher.h"
#include "sensor_msgs/msg/joint_state.hpp"

namespace pruning_arm_control
{
using controller_interface::CallbackReturn;
using controller_interface::InterfaceConfiguration;
using controller_interface::interface_configuration_type;
using geometry_msgs::msg::PoseStamped;
using pruning_sil_msgs::msg::ArmStatus;
using pruning_sil_msgs::msg::OperatorHold;
using pruning_sil_msgs::msg::SafetyDecision;
using sensor_msgs::msg::JointState;

namespace
{
const std::vector<std::string> kInterfaces{
  "tool/position.x", "tool/position.y", "tool/position.z", "tool/orientation.w", "tool/orientation.x",
  "tool/orientation.y", "tool/orientation.z", "jaw/closure"};

geometry_msgs::msg::Pose message_of(const Pose & pose)
{
  geometry_msgs::msg::Pose out;
  out.position.x = pose[0];
  out.position.y = pose[1];
  out.position.z = pose[2];
  out.orientation.w = pose[3];
  out.orientation.x = pose[4];
  out.orientation.y = pose[5];
  out.orientation.z = pose[6];
  return out;
}

std::int64_t nanoseconds(const builtin_interfaces::msg::Time & stamp)
{
  return static_cast<std::int64_t>(stamp.sec) * 1'000'000'000 + stamp.nanosec;
}
}  // namespace

class GatedToolController : public controller_interface::ControllerInterface
{
public:
  CallbackReturn on_init() override
  {
    auto_declare<double>("deadline_s", 0.25);
    auto_declare<double>("max_age_s", 0.35);
    auto_declare<std::string>("world_frame", "world");
    auto_declare<bool>("stop_at_the_arm", true);
    return CallbackReturn::SUCCESS;
  }

  InterfaceConfiguration command_interface_configuration() const override
  {
    return {interface_configuration_type::INDIVIDUAL, kInterfaces};
  }

  InterfaceConfiguration state_interface_configuration() const override
  {
    return {interface_configuration_type::INDIVIDUAL, kInterfaces};
  }

  CallbackReturn on_configure(const rclcpp_lifecycle::State &) override
  {
    const auto node = get_node();
    Limits limits;
    limits.deadline_ns = std::llround(node->get_parameter("deadline_s").as_double() * 1e9);
    limits.max_age_ns = std::llround(node->get_parameter("max_age_s").as_double() * 1e9);
    try {
      watch_ = std::make_unique<CommandWatch>(limits);
    } catch (const std::invalid_argument & problem) {
      RCLCPP_ERROR(node->get_logger(), "%s", problem.what());
      return CallbackReturn::FAILURE;
    }
    world_frame_ = node->get_parameter("world_frame").as_string();
    const auto reliable = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
    pose_subscription_ = node->create_subscription<PoseStamped>(
      "/pruning/gated/command_pose", reliable, [this](PoseStamped::ConstSharedPtr m) {pose_ = m; pair();});
    jaw_subscription_ = node->create_subscription<JointState>(
      "/pruning/gated/jaw", reliable, [this](JointState::ConstSharedPtr m) {jaw_ = m; pair();});
    stop_ = false;
    operator_subscription_.reset();
    decision_subscription_.reset();
    if (node->get_parameter("stop_at_the_arm").as_bool()) {
      // An operator's hold is kept for late listeners, so one from before the start counts. It ends only when this
      // controller is configured again.
      operator_subscription_ = node->create_subscription<OperatorHold>(
        "/pruning/operator/hold", rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local(),
        [this](OperatorHold::ConstSharedPtr m) {if (m->hold) {stop_ = true;}});
      decision_subscription_ = node->create_subscription<SafetyDecision>(
        "/pruning/safety/decision", reliable, [this](SafetyDecision::ConstSharedPtr m) {
          if (!m->passed) {stop_ = true;}
        });
    }
    status_ = node->create_publisher<ArmStatus>("/pruning/arm/status", rclcpp::QoS(rclcpp::KeepLast(200)).reliable());
    realtime_status_ = std::make_unique<realtime_tools::RealtimePublisher<ArmStatus>>(status_);
    realtime_status_->msg_.header.frame_id = world_frame_;
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State &) override
  {
    newest_.writeFromNonRT(std::nullopt);
    updates_ = since_command_ = 0;
    const Target measured = read();
    if (!watch_->start(measured, get_node()->now().nanoseconds())) {
      RCLCPP_ERROR(get_node()->get_logger(), "the arm does not say where it is; not started");
      return CallbackReturn::ERROR;
    }
    write(measured);
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override
  {
    const Target measured = read();
    if (usable(measured.pose)) {write(measured);}  // the arm stays where it is, not on its way to the last command
    return CallbackReturn::SUCCESS;
  }

  controller_interface::return_type update(const rclcpp::Time & time, const rclcpp::Duration &) override
  {
    const Target measured = read();
    const std::int64_t obeyed = watch_->obeyed_ns();
    const State before = watch_->state();
    const Target & out = watch_->update(
      measured, *newest_.readFromRT(), time.nanoseconds(), stop_.load());
    write(out);
    ++updates_;
    since_command_ = watch_->obeyed_ns() != obeyed ? 0 : since_command_ + 1;
    if (before != watch_->state() && watch_->state() == State::kHeld) {
      held_at_update_ = updates_;
    }
    if (realtime_status_->trylock()) {
      auto & status = realtime_status_->msg_;
      status.header.stamp = time;
      status.update = updates_;
      status.state = static_cast<std::uint8_t>(watch_->state());
      status.reason = static_cast<std::uint8_t>(watch_->reason());
      status.updates_since_command = since_command_;
      status.held_at_update = watch_->state() == State::kHeld ? held_at_update_ : 0;
      status.command_stamp = rclcpp::Time(watch_->obeyed_ns());
      status.measured = message_of(measured.pose);
      status.commanded = message_of(out.pose);
      status.jaw_measured = measured.jaw;
      status.jaw_commanded = out.jaw;
      realtime_status_->unlockAndPublish();
    }
    return controller_interface::return_type::OK;
  }

private:
  Target read() const
  {
    Target out;
    for (std::size_t i = 0; i < 7; ++i) {out.pose[i] = state_interfaces_[i].get_value();}
    out.jaw = state_interfaces_[7].get_value();
    return out;
  }

  void write(const Target & target)
  {
    for (std::size_t i = 0; i < 7; ++i) {command_interfaces_[i].set_value(target.pose[i]);}
    command_interfaces_[7].set_value(target.jaw);
  }

  /// Both halves of one command, in either order. Not in the control loop.
  void pair()
  {
    if (!pose_ || !jaw_ || nanoseconds(pose_->header.stamp) != nanoseconds(jaw_->header.stamp)) {return;}
    Command command;
    command.stamp_ns = nanoseconds(pose_->header.stamp);
    command.frame_ok = pose_->header.frame_id == world_frame_;
    const auto & p = pose_->pose.position;
    const auto & q = pose_->pose.orientation;
    command.target.pose = {p.x, p.y, p.z, q.w, q.x, q.y, q.z};
    command.target.jaw = jaw_->position.size() == 1 ? jaw_->position[0] : std::nan("");
    newest_.writeFromNonRT(command);
  }

  std::unique_ptr<CommandWatch> watch_;
  std::string world_frame_;
  PoseStamped::ConstSharedPtr pose_;
  JointState::ConstSharedPtr jaw_;
  realtime_tools::RealtimeBuffer<std::optional<Command>> newest_;
  rclcpp::Subscription<PoseStamped>::SharedPtr pose_subscription_;
  rclcpp::Subscription<JointState>::SharedPtr jaw_subscription_;
  rclcpp::Subscription<OperatorHold>::SharedPtr operator_subscription_;
  rclcpp::Subscription<SafetyDecision>::SharedPtr decision_subscription_;
  std::atomic<bool> stop_{false};
  rclcpp::Publisher<ArmStatus>::SharedPtr status_;
  std::unique_ptr<realtime_tools::RealtimePublisher<ArmStatus>> realtime_status_;
  std::uint64_t updates_{0}, held_at_update_{0};
  std::uint32_t since_command_{0};
};

}  // namespace pruning_arm_control

PLUGINLIB_EXPORT_CLASS(pruning_arm_control::GatedToolController, controller_interface::ControllerInterface)
