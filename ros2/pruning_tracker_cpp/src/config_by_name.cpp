#include "pruning_tracker_cpp/config_by_name.hpp"

#include <cmath>
#include <map>
#include <stdexcept>
#include <variant>

namespace pruning_tracker_cpp
{
namespace
{
using Field = std::variant<int TrackerConfig::*, double TrackerConfig::*, bool TrackerConfig::*>;

const std::map<std::string, Field> & fields()
{
  static const std::map<std::string, Field> table = {
    {"roi_half_x_px", &TrackerConfig::roi_half_x_px},
    {"roi_half_y_px", &TrackerConfig::roi_half_y_px},
    {"max_features", &TrackerConfig::max_features},
    {"min_features", &TrackerConfig::min_features},
    {"feature_quality_level", &TrackerConfig::feature_quality_level},
    {"replenish_features", &TrackerConfig::replenish_features},
    {"max_roundtrip_error_px", &TrackerConfig::max_roundtrip_error_px},
    {"max_lk_error", &TrackerConfig::max_lk_error},
    {"max_flow_residual_px", &TrackerConfig::max_flow_residual_px},
    {"min_patch_std", &TrackerConfig::min_patch_std},
    {"min_patch_correlation", &TrackerConfig::min_patch_correlation},
    {"min_confidence", &TrackerConfig::min_confidence},
    {"depth_radius_px", &TrackerConfig::depth_radius_px},
    {"min_depth_valid_fraction", &TrackerConfig::min_depth_valid_fraction},
    {"min_depth_m", &TrackerConfig::min_depth_m},
    {"max_depth_m", &TrackerConfig::max_depth_m},
    {"max_depth_spread_m", &TrackerConfig::max_depth_spread_m},
    {"max_world_jump_m", &TrackerConfig::max_world_jump_m},
    {"min_unmasked_patch_elements", &TrackerConfig::min_unmasked_patch_elements},
    {"motion_prior", &TrackerConfig::motion_prior},
    {"lk_window_px", &TrackerConfig::lk_window_px},
    {"dense_points", &TrackerConfig::dense_points},
    {"dense_spacing_px", &TrackerConfig::dense_spacing_px},
    {"nearest_cluster_depth", &TrackerConfig::nearest_cluster_depth},
    {"cluster_radius_px", &TrackerConfig::cluster_radius_px},
    {"cluster_gap_m", &TrackerConfig::cluster_gap_m},
    {"pixel_centre", &TrackerConfig::pixel_centre},
    {"jaw_count_and_match", &TrackerConfig::jaw_count_and_match},
    {"jaw_match_min_elements", &TrackerConfig::jaw_match_min_elements},
    {"jaw_match_min_correlation", &TrackerConfig::jaw_match_min_correlation},
    {"exclude_jaw_pixels", &TrackerConfig::exclude_jaw_pixels},
  };
  return table;
}

const Field & field(const std::string & name)
{
  const auto found = fields().find(name);
  if (found == fields().end()) {throw std::invalid_argument("no tracker setting named " + name);}
  return found->second;
}
}  // namespace

std::vector<std::string> config_names()
{
  std::vector<std::string> names;
  for (const auto & entry : fields()) {names.push_back(entry.first);}
  return names;
}

void set_by_name(TrackerConfig & config, const std::string & name, double value)
{
  const Field & which = field(name);
  if (const auto * number = std::get_if<double TrackerConfig::*>(&which)) {
    config.**number = value;
  } else if (const auto * flag = std::get_if<bool TrackerConfig::*>(&which)) {
    config.**flag = value != 0.0;
  } else {
    if (!std::isfinite(value) || value != std::floor(value) || std::abs(value) > 1e6) {
      throw std::invalid_argument(name + " must be a whole number");
    }
    config.*std::get<int TrackerConfig::*>(which) = static_cast<int>(value);
  }
}

double get_by_name(const TrackerConfig & config, const std::string & name)
{
  return std::visit([&](auto member) {return static_cast<double>(config.*member);}, field(name));
}

}  // namespace pruning_tracker_cpp
