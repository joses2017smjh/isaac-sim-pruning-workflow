// Settings by the names they have in Python, for the ROS node and the C interface.
#ifndef PRUNING_TRACKER_CPP__CONFIG_BY_NAME_HPP_
#define PRUNING_TRACKER_CPP__CONFIG_BY_NAME_HPP_

#include <string>
#include <vector>

#include "pruning_tracker_cpp/point_tracker.hpp"

namespace pruning_tracker_cpp
{

/// Every name set_by_name() knows.
std::vector<std::string> config_names();

/// Sets one field; a switch is on for any value but 0. Throws std::invalid_argument on an unknown name,
/// and on a fraction for a whole number.
void set_by_name(TrackerConfig & config, const std::string & name, double value);

/// The field's value; throws std::invalid_argument on an unknown name.
double get_by_name(const TrackerConfig & config, const std::string & name);

}  // namespace pruning_tracker_cpp

#endif  // PRUNING_TRACKER_CPP__CONFIG_BY_NAME_HPP_
