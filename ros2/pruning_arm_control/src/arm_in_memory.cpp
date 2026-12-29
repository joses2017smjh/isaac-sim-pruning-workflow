// A stand-in for the arm: a pose and a jaw in memory that move towards what they are told, never faster than a limit.
//
// There is no robot, no simulator and no physics behind it. It is there so that the controller, its watchdog and the
// gate can be run and killed as real processes. It never overshoots and never coasts, so how far a real arm travels
// after a stop cannot be read from it.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "hardware_interface/system_interface.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace pruning_arm_control
{
using hardware_interface::CallbackReturn;
using hardware_interface::return_type;

class ArmInMemory : public hardware_interface::SystemInterface
{
public:
  CallbackReturn on_init(const hardware_interface::HardwareInfo & info) override
  {
    if (SystemInterface::on_init(info) != CallbackReturn::SUCCESS) {return CallbackReturn::ERROR;}
    const auto number = [&](const std::string & name, double fallback) {
        const auto found = info_.hardware_parameters.find(name);
        return found == info_.hardware_parameters.end() ? fallback : std::stod(found->second);
      };
    lag_s_ = number("lag_s", 0.15);
    max_speed_ = number("max_speed_m_s", 0.1);
    jaw_speed_ = number("jaw_speed_per_s", 1.0);
    const char * names[8] = {
      "position.x", "position.y", "position.z", "orientation.w", "orientation.x", "orientation.y",
      "orientation.z", "closure"};
    for (std::size_t i = 0; i < 8; ++i) {
      names_.emplace_back(names[i]);
      state_.push_back(number("start." + names_.back(), i == 3 ? 1.0 : 0.0));
    }
    command_ = state_;
    return lag_s_ > 0 && max_speed_ > 0 && jaw_speed_ > 0 ? CallbackReturn::SUCCESS : CallbackReturn::ERROR;
  }

  std::vector<hardware_interface::StateInterface> export_state_interfaces() override
  {
    std::vector<hardware_interface::StateInterface> out;
    for (std::size_t i = 0; i < 8; ++i) {out.emplace_back(i < 7 ? "tool" : "jaw", names_[i], &state_[i]);}
    return out;
  }

  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override
  {
    std::vector<hardware_interface::CommandInterface> out;
    for (std::size_t i = 0; i < 8; ++i) {out.emplace_back(i < 7 ? "tool" : "jaw", names_[i], &command_[i]);}
    return out;
  }

  return_type read(const rclcpp::Time &, const rclcpp::Duration & period) override
  {
    const double dt = std::clamp(period.seconds(), 0.0, 0.1);
    const double share = 1.0 - std::exp(-dt / lag_s_);
    double step[3], length = 0.0;
    for (std::size_t i = 0; i < 3; ++i) {
      step[i] = share * (command_[i] - state_[i]);
      length += step[i] * step[i];
    }
    length = std::sqrt(length);
    const double scale = length > max_speed_ * dt ? max_speed_ * dt / length : 1.0;
    for (std::size_t i = 0; i < 3; ++i) {state_[i] += scale * step[i];}
    // The shorter way round, then back to length one.
    double dot = 0.0, norm = 0.0;
    for (std::size_t i = 3; i < 7; ++i) {dot += state_[i] * command_[i];}
    for (std::size_t i = 3; i < 7; ++i) {
      state_[i] += share * ((dot < 0 ? -command_[i] : command_[i]) - state_[i]);
      norm += state_[i] * state_[i];
    }
    for (std::size_t i = 3; i < 7; ++i) {state_[i] /= std::sqrt(norm);}
    state_[7] += std::clamp(command_[7] - state_[7], -jaw_speed_ * dt, jaw_speed_ * dt);
    return return_type::OK;
  }

  return_type write(const rclcpp::Time &, const rclcpp::Duration &) override {return return_type::OK;}

private:
  std::vector<std::string> names_;
  std::vector<double> state_, command_;
  double lag_s_{0.15}, max_speed_{0.1}, jaw_speed_{1.0};
};

}  // namespace pruning_arm_control

PLUGINLIB_EXPORT_CLASS(pruning_arm_control::ArmInMemory, hardware_interface::SystemInterface)
