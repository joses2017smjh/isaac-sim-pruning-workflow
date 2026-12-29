#ifndef PRUNING_SIL_CPP__SAFETY_GATE_NODE_HPP_
#define PRUNING_SIL_CPP__SAFETY_GATE_NODE_HPP_

#include <memory>

#include "rclcpp/rclcpp.hpp"

namespace pruning_sil_cpp
{

/// The safety gate as a node. It works from the moment it is in an executor; the managed gate decides when that is.
/// Throws std::invalid_argument on parameters the gate cannot work with.
std::shared_ptr<rclcpp::Node> make_safety_gate_node(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

}  // namespace pruning_sil_cpp

#endif  // PRUNING_SIL_CPP__SAFETY_GATE_NODE_HPP_
