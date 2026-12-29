// See point_tracker.hpp. The order of the checks, and which numbers are 32-bit, follow the
// Python reference on purpose: both decide the same way only if they round the same way.
#include "pruning_tracker_cpp/point_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <stdexcept>
#include <utility>

namespace pruning_tracker_cpp
{
namespace
{
constexpr double kPixelCentre = 0.5;

/// numpy.rint: halves go to the even number.
int nearest(double value) {return static_cast<int>(std::nearbyint(value));}

/// numpy.median of a list that is not empty.
double median(std::vector<double> values)
{
  const std::size_t half = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + half, values.end());
  const double upper = values[half];
  if (values.size() % 2 == 1) {return upper;}
  return 0.5 * (upper + *std::max_element(values.begin(), values.begin() + half));
}

/// numpy.percentile with its default linear interpolation, on sorted values.
double percentile(const std::vector<double> & sorted, double q)
{
  const double at = q / 100.0 * static_cast<double>(sorted.size() - 1);
  const auto below = static_cast<std::size_t>(std::floor(at));
  const std::size_t above = std::min(below + 1, sorted.size() - 1);
  return sorted[below] + (sorted[above] - sorted[below]) * (at - static_cast<double>(below));
}

bool in_mask(const cv::Mat & mask, cv::Point2f point)
{
  if (mask.empty() || !std::isfinite(point.x) || !std::isfinite(point.y)) {return false;}
  const int x = nearest(point.x), y = nearest(point.y);
  return x >= 0 && x < mask.cols && y >= 0 && y < mask.rows && mask.at<uchar>(y, x) != 0;
}

cv::Mat grey(const cv::Mat & rgb)
{
  if (rgb.type() != CV_8UC3) {throw std::invalid_argument("rgb must be an 8-bit image with 3 channels");}
  cv::Mat gray;
  cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
  return gray;
}

cv::Mat checked_mask(const cv::Mat & mask, const cv::Size & size)
{
  if (mask.empty()) {return cv::Mat();}
  if (mask.type() != CV_8UC1 || mask.size() != size) {
    throw std::invalid_argument("the mask must be an 8-bit image of the picture's size");
  }
  return mask.clone();
}

cv::Mat patch_at(const cv::Mat & image, cv::Point2f centre)
{
  cv::Mat as_float, patch;
  image.convertTo(as_float, CV_32F);
  cv::getRectSubPix(as_float, cv::Size(kPatchSizePx, kPatchSizePx), centre, patch);
  return patch;
}

/// Everything within ``roi`` pixels of the target, for a corner search.
cv::Mat region_of(const cv::Mat & gray, int x, int y, int half_x, int half_y)
{
  cv::Mat region = cv::Mat::zeros(gray.size(), CV_8UC1);
  const int left = std::max(0, x - half_x), top = std::max(0, y - half_y);
  const int right = std::min(gray.cols, x + half_x + 1), bottom = std::min(gray.rows, y + half_y + 1);
  if (right > left && bottom > top) {region(cv::Rect(left, top, right - left, bottom - top)) = 255;}
  return region;
}

cv::Vec3d to_world(
  double u, double v, double z, const cv::Matx33d & matrix, const cv::Matx44d & world_from_optical)
{
  const cv::Vec3d ray = matrix.inv(cv::DECOMP_LU) * cv::Vec3d(u, v, 1.0);
  const cv::Vec3d optical = ray * (z / ray[2]);
  cv::Vec3d world;
  for (int row = 0; row < 3; ++row) {
    world[row] = world_from_optical(row, 3);
    for (int col = 0; col < 3; ++col) {world[row] += world_from_optical(row, col) * optical[col];}
  }
  return world;
}

/// project_depth_to_world's checks of the calibration.
bool calibration_holds(const cv::Matx33d & k, const cv::Matx44d & t)
{
  for (const double value : k.val) {if (!std::isfinite(value)) {return false;}}
  for (const double value : t.val) {if (!std::isfinite(value)) {return false;}}
  const auto near = [](double a, double b, double absolute) {
      return std::abs(a - b) <= absolute + 1e-5 * std::abs(b);
    };
  if (k(0, 0) <= 0 || k(1, 1) <= 0) {return false;}
  if (!near(k(2, 0), 0, 1e-8) || !near(k(2, 1), 0, 1e-8) || !near(k(2, 2), 1, 1e-8)) {return false;}
  for (int col = 0; col < 4; ++col) {if (!near(t(3, col), col == 3 ? 1 : 0, 1e-8)) {return false;}}
  const cv::Matx33d r = t.get_minor<3, 3>(0, 0);
  const cv::Matx33d product = r.t() * r;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      if (!near(product(row, col), row == col ? 1 : 0, 1e-5)) {return false;}
    }
  }
  return near(cv::determinant(r), 1.0, 1e-5);
}
}  // namespace

void TrackerConfig::validate() const
{
  const auto need = [](bool holds, const char * what) {
      if (!holds) {throw std::invalid_argument(what);}
    };
  const auto positive = [](double value) {return std::isfinite(value) && value > 0;};
  const auto share = [](double value) {return value > 0 && value <= 1;};
  need(min_features >= 3 && max_features >= min_features, "require 3 <= min_features <= max_features");
  need(roi_half_x_px >= 3 && roi_half_y_px >= 3, "roi_half_size_px must be at least 3");
  need(depth_radius_px >= 0, "depth_radius_px must be nonnegative");
  need(share(feature_quality_level), "feature_quality_level must be in (0, 1]");
  need(
    share(min_confidence) && share(min_patch_correlation) && share(min_depth_valid_fraction),
    "min_confidence, min_patch_correlation and min_depth_valid_fraction must be in (0, 1]");
  need(
    positive(max_roundtrip_error_px) && positive(max_lk_error) && positive(max_flow_residual_px) &&
    positive(min_patch_std) && positive(min_depth_m) && positive(max_depth_spread_m) &&
    positive(max_world_jump_m), "every limit must be finite and positive");
  need(std::isfinite(max_depth_m) && max_depth_m > min_depth_m, "max_depth_m must exceed min_depth_m");
  need(
    min_unmasked_patch_elements >= 1 && min_unmasked_patch_elements <= kPatchElements,
    "min_unmasked_patch_elements must be in 1..169");
  need(lk_window_px >= 5 && lk_window_px % 2 == 1, "lk_window_px must be odd and at least 5");
  need(
    cluster_radius_px >= 1 && cluster_gap_m > 0 && dense_spacing_px >= 2,
    "cluster_radius_px, cluster_gap_m and dense_spacing_px must be positive");
  need(pixel_centre == 0.0 || pixel_centre == 0.5, "pixel_centre is 0.0 or 0.5");
}

PointTracker::PointTracker(const TrackerConfig & config)
: config_(config) {config_.validate();}

Measurement PointTracker::result(const std::string & state, const std::string & reason) const
{
  Measurement out;
  out.state = state;
  out.reason = reason;
  out.pixel = pixel_;
  out.feature_count = static_cast<int>(points_.size());
  out.requires_reinitialize = lost_;
  return out;
}

Measurement PointTracker::lose(const std::string & reason, const std::string & detail)
{
  lost_ = true;
  Measurement out = result("tracking_lost", reason);
  out.detail = detail;
  return out;
}

Measurement PointTracker::initialize(
  const cv::Mat & rgb, cv::Point2f pixel, const cv::Mat & depth, const cv::Mat & mask)
{
  const cv::Mat gray = grey(rgb);
  if (!(pixel.x >= 0 && pixel.x < gray.cols && pixel.y >= 0 && pixel.y < gray.rows)) {
    throw std::invalid_argument("initial pixel is outside image");
  }
  previous_mask_ = checked_mask(mask, gray.size());
  current_mask_.release();
  previous_gray_ = gray;
  previous_depth_.release();
  previous_camera_.reset();
  pixel_ = pixel;
  points_.clear();
  last_world_.reset();
  initial_count_ = 0;
  lost_ = true;
  const int x = nearest(pixel.x), y = nearest(pixel.y);
  cv::Mat region = region_of(gray, x, y, config_.roi_half_x_px, config_.roi_half_y_px);
  if (!depth.empty()) {
    const Depth at = depth_sample(depth, pixel);
    if (!at.z) {
      Measurement out = result("initialization_failed", "invalid_initial_depth");
      out.detail = at.refused;
      return out;
    }
    const auto z = static_cast<float>(*at.z), spread = static_cast<float>(config_.max_depth_spread_m);
    for (int row = 0; row < gray.rows; ++row) {
      for (int col = 0; col < gray.cols; ++col) {
        const float value = depth.at<float>(row, col);
        if (!(std::isfinite(value) && std::abs(value - z) <= spread)) {region.at<uchar>(row, col) = 0;}
      }
    }
  }
  if (!previous_mask_.empty()) {region.setTo(0, previous_mask_);}
  cv::goodFeaturesToTrack(
    gray, points_, config_.max_features, config_.feature_quality_level, 3, region, 3);
  if (config_.dense_points && !depth.empty()) {add_grid(depth, config_.max_features);}
  initial_count_ = static_cast<int>(points_.size());
  if (initial_count_ < config_.min_features) {
    return result("initialization_failed", "insufficient_texture");
  }
  lost_ = false;
  return result("initialized", "awaiting_rgb_depth_measurement");
}

void PointTracker::add_grid(const cv::Mat & depth, int most)
{
  const int x = nearest(pixel_.x), y = nearest(pixel_.y), step = config_.dense_spacing_px;
  const int right = std::min(depth.cols, x + config_.roi_half_x_px + 1);
  const int bottom = std::min(depth.rows, y + config_.roi_half_y_px + 1);
  const double here = depth.at<float>(y, x);
  std::vector<std::pair<double, cv::Point2f>> found;
  for (int v = std::max(0, y - config_.roi_half_y_px); v < bottom; v += step) {
    for (int u = std::max(0, x - config_.roi_half_x_px); u < right; u += step) {
      const double z = depth.at<float>(v, u);
      if (!std::isfinite(z) || !(std::abs(z - here) <= config_.max_depth_spread_m)) {continue;}
      if (!previous_mask_.empty() && previous_mask_.at<uchar>(v, u) != 0) {continue;}
      double apart = std::numeric_limits<double>::infinity();
      for (const cv::Point2f & point : points_) {
        const double dx = u - static_cast<double>(point.x), dy = v - static_cast<double>(point.y);
        apart = std::min(apart, std::sqrt(dx * dx + dy * dy));
      }
      if (apart < step / 2.0) {continue;}
      const double dx = u - static_cast<double>(pixel_.x), dy = v - static_cast<double>(pixel_.y);
      found.emplace_back(
        std::sqrt(dx * dx + dy * dy), cv::Point2f(static_cast<float>(u), static_cast<float>(v)));
    }
  }
  std::stable_sort(
    found.begin(), found.end(), [](const auto & a, const auto & b) {return a.first < b.first;});
  const auto room = static_cast<std::size_t>(std::max(0, most - static_cast<int>(points_.size())));
  for (std::size_t i = 0; i < std::min(room, found.size()); ++i) {points_.push_back(found[i].second);}
}

void PointTracker::add_corners(const cv::Mat & depth, double depth_m)
{
  const int have = static_cast<int>(points_.size());
  const int capacity = std::min(std::min(initial_count_, config_.max_features) - have, have);
  if (capacity <= 0) {return;}
  const int x = nearest(pixel_.x), y = nearest(pixel_.y);
  cv::Mat region = region_of(previous_gray_, x, y, config_.roi_half_x_px, config_.roi_half_y_px);
  const auto z = static_cast<float>(depth_m), spread = static_cast<float>(config_.max_depth_spread_m);
  for (int row = 0; row < depth.rows; ++row) {
    for (int col = 0; col < depth.cols; ++col) {
      const float value = depth.at<float>(row, col);
      if (!std::isfinite(value) || std::abs(value - z) > spread) {region.at<uchar>(row, col) = 0;}
    }
  }
  if (!previous_mask_.empty()) {region.setTo(0, previous_mask_);}
  for (const cv::Point2f & point : points_) {
    cv::circle(region, cv::Point(nearest(point.x), nearest(point.y)), 3, cv::Scalar(0), -1);
  }
  std::vector<cv::Point2f> corners;
  cv::goodFeaturesToTrack(
    previous_gray_, corners, capacity, config_.feature_quality_level, 3, region, 3);
  points_.insert(points_.end(), corners.begin(), corners.end());
}

std::vector<cv::Point2d> PointTracker::predicted(const std::vector<cv::Point2f> & points) const
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<cv::Point2d> out(points.size(), cv::Point2d(nan, nan));
  if (previous_depth_.empty() || !previous_camera_ || !current_camera_) {return out;}
  for (std::size_t i = 0; i < points.size(); ++i) {
    const int x = nearest(points[i].x), y = nearest(points[i].y);
    if (x < 0 || x >= previous_depth_.cols || y < 0 || y >= previous_depth_.rows) {continue;}
    const double z = previous_depth_.at<float>(y, x);
    if (!std::isfinite(z) || z < config_.min_depth_m || z > config_.max_depth_m) {continue;}
    const cv::Vec3d world = to_world(
      points[i].x + kPixelCentre, points[i].y + kPixelCentre, z, previous_camera_->matrix,
      previous_camera_->world_from_optical);
    const cv::Matx44d & pose = current_camera_->world_from_optical;
    cv::Vec3d local(0, 0, 0);
    for (int col = 0; col < 3; ++col) {
      for (int row = 0; row < 3; ++row) {local[col] += (world[row] - pose(row, 3)) * pose(row, col);}
    }
    const cv::Vec3d image = current_camera_->matrix * local;
    out[i] = cv::Point2d(image[0] / image[2] - kPixelCentre, image[1] / image[2] - kPixelCentre);
  }
  return out;
}

PointTracker::Flow PointTracker::track_points(const cv::Mat & gray) const
{
  Flow out;
  const cv::Size window(config_.lk_window_px, config_.lk_window_px);
  const cv::TermCriteria stop(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 30, 0.01);
  std::vector<cv::Point2d> expected(points_.begin(), points_.end());
  cv::Point2d of_pixel(0, 0);
  if (config_.motion_prior) {
    const std::vector<cv::Point2d> by_camera = predicted(points_);
    const cv::Point2d pixel = predicted({pixel_})[0];
    if (std::isfinite(pixel.x) && std::isfinite(pixel.y)) {of_pixel = pixel - cv::Point2d(pixel_);}
    for (std::size_t i = 0; i < points_.size(); ++i) {
      const bool known = std::isfinite(by_camera[i].x) && std::isfinite(by_camera[i].y);
      // A point without a depth of its own is expected to move as the tracked pixel does.
      expected[i] = known ? by_camera[i] : cv::Point2d(points_[i]) + of_pixel;
    }
  }
  std::vector<cv::Point2f> forward, backward;
  std::vector<uchar> found, found_back;
  std::vector<float> errors, errors_back;
  int flags = 0;
  // The default tracker starts at the point itself without the flag; the repaired one passes the start on.
  if (config_.motion_prior || config_.lk_window_px != 15) {
    flags = cv::OPTFLOW_USE_INITIAL_FLOW;
    forward.assign(expected.begin(), expected.end());
    backward = points_;
  }
  cv::calcOpticalFlowPyrLK(
    previous_gray_, gray, points_, forward, found, errors, window, 3, stop, flags);
  cv::calcOpticalFlowPyrLK(
    gray, previous_gray_, forward, backward, found_back, errors_back, window, 3, stop, flags);
  std::vector<std::size_t> valid;
  for (std::size_t i = 0; i < points_.size(); ++i) {
    const cv::Point2f to = forward[i], back = points_[i] - backward[i];
    const float roundtrip = std::sqrt(back.x * back.x + back.y * back.y);
    const bool holds = found[i] != 0 && found_back[i] != 0 && std::isfinite(to.x) && std::isfinite(to.y) &&
      std::isfinite(roundtrip) && roundtrip <= static_cast<float>(config_.max_roundtrip_error_px) &&
      std::isfinite(errors[i]) && errors[i] <= static_cast<float>(config_.max_lk_error) &&
      to.x >= 0 && to.x < static_cast<float>(gray.cols) && to.y >= 0 && to.y < static_cast<float>(gray.rows);
    // A point on the robot's own pixels, now or one frame before, never votes.
    if (holds && !in_mask(current_mask_, to) && !(!current_mask_.empty() && in_mask(previous_mask_, points_[i]))) {
      valid.push_back(i);
    }
  }
  const auto enough = [this](const auto & list) {
      return static_cast<int>(list.size()) >= config_.min_features;
    };
  if (!enough(valid)) {
    out.refused = "too_few_roundtrip_inliers";
    return out;
  }
  // What the images say beyond the camera's own motion. Without a prior this is the plain flow.
  const auto middle_of = [&](const std::vector<std::size_t> & list) {
      std::vector<double> dx, dy;
      for (const std::size_t i : list) {
        dx.push_back(forward[i].x - expected[i].x);
        dy.push_back(forward[i].y - expected[i].y);
      }
      return cv::Point2d(median(dx), median(dy));
    };
  cv::Point2d middle = middle_of(valid);
  std::vector<std::size_t> coherent;
  for (const std::size_t i : valid) {
    const cv::Point2d off = cv::Point2d(forward[i]) - expected[i] - middle;
    if (std::sqrt(off.x * off.x + off.y * off.y) <= config_.max_flow_residual_px) {coherent.push_back(i);}
  }
  if (!enough(coherent)) {
    out.refused = "incoherent_motion";
    return out;
  }
  middle = middle_of(coherent);
  for (const std::size_t i : coherent) {out.points.push_back(forward[i]);}
  out.of_pixel = cv::Point2f(of_pixel + middle);
  return out;
}

double PointTracker::appearance(const cv::Mat & gray, cv::Point2f next, bool & too_few_visible) const
{
  too_few_visible = false;
  cv::Mat keep(kPatchSizePx, kPatchSizePx, CV_8UC1, cv::Scalar(1));
  int kept = kPatchElements;
  const bool masked = !current_mask_.empty();
  if (masked) {
    const auto as_flags = [](const cv::Mat & mask) {
        cv::Mat flags;
        cv::threshold(mask, flags, 0, 1, cv::THRESH_BINARY);
        return flags;
      };
    const cv::Mat before = previous_mask_.empty() ?
      cv::Mat::zeros(gray.size(), CV_8UC1) : as_flags(previous_mask_);
    const cv::Mat old_mask = patch_at(before, pixel_), new_mask = patch_at(as_flags(current_mask_), next);
    kept = 0;
    for (int i = 0; i < kPatchElements; ++i) {
      const bool seen = !(old_mask.at<float>(i / kPatchSizePx, i % kPatchSizePx) > 0) &&
        !(new_mask.at<float>(i / kPatchSizePx, i % kPatchSizePx) > 0);
      keep.at<uchar>(i / kPatchSizePx, i % kPatchSizePx) = seen ? 1 : 0;
      kept += seen ? 1 : 0;
    }
  }
  std::vector<double> old_values, new_values;
  if (kept > 0) {
    const cv::Mat old_patch = patch_at(previous_gray_, pixel_), new_patch = patch_at(gray, next);
    for (int i = 0; i < kPatchElements; ++i) {
      const int row = i / kPatchSizePx, col = i % kPatchSizePx;
      if (keep.at<uchar>(row, col) == 0) {continue;}
      old_values.push_back(old_patch.at<float>(row, col));
      new_values.push_back(new_patch.at<float>(row, col));
    }
  }
  const auto spread = [](const std::vector<double> & values, double & mean) {
      mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
      double sum = 0.0;
      for (const double value : values) {sum += (value - mean) * (value - mean);}
      return std::sqrt(sum / static_cast<double>(values.size()));
    };
  double correlation = 0.0;
  if (kept > 0) {
    double old_mean = 0.0, new_mean = 0.0;
    const double old_std = spread(old_values, old_mean), new_std = spread(new_values, new_mean);
    if (std::min(old_std, new_std) >= config_.min_patch_std) {
      double sum = 0.0;
      for (std::size_t i = 0; i < old_values.size(); ++i) {
        sum += (old_values[i] - old_mean) * (new_values[i] - new_mean);
      }
      correlation = std::clamp(sum / static_cast<double>(kept) / (old_std * new_std), -1.0, 1.0);
    }
  }
  if (masked && kept < config_.min_unmasked_patch_elements) {
    const bool still_matches = config_.jaw_count_and_match && kept > 0 &&
      kept >= config_.jaw_match_min_elements && correlation >= config_.jaw_match_min_correlation;
    too_few_visible = !still_matches;
  }
  // A point under the robot's own jaw is covered, however much of the patch around it is visible.
  if (config_.exclude_jaw_pixels && in_mask(current_mask_, next)) {too_few_visible = true;}
  return correlation;
}

PointTracker::Depth PointTracker::depth_sample(const cv::Mat & depth, cv::Point2f pixel) const
{
  Depth out;
  if (depth.size() != previous_gray_.size() || depth.type() != CV_32FC1) {
    out.refused = "shape_mismatch";
    return out;
  }
  const int x = nearest(pixel.x), y = nearest(pixel.y);
  const int radius = config_.nearest_cluster_depth ? config_.cluster_radius_px : config_.depth_radius_px;
  if (x - radius < 0 || y - radius < 0 || x + radius >= depth.cols || y + radius >= depth.rows) {
    out.refused = "window_outside_image";
    return out;
  }
  cv::Mat own = depth;
  if (config_.exclude_jaw_pixels && !previous_mask_.empty()) {
    // The jaw's distance is never the branch's. previous_mask_ is the mask of the frame being measured here.
    own = depth.clone();
    own.setTo(std::numeric_limits<float>::quiet_NaN(), previous_mask_);
  }
  return config_.nearest_cluster_depth ? depth_of_nearest_cluster(own, x, y) : depth_in_window(own, x, y);
}

PointTracker::Depth PointTracker::depth_in_window(const cv::Mat & depth, int x, int y) const
{
  Depth out;
  const int radius = config_.depth_radius_px, side = 2 * radius + 1;
  std::vector<double> values;
  for (int row = y - radius; row <= y + radius; ++row) {
    for (int col = x - radius; col <= x + radius; ++col) {
      const double z = depth.at<float>(row, col);
      if (std::isfinite(z) && z >= config_.min_depth_m && z <= config_.max_depth_m) {values.push_back(z);}
    }
  }
  out.valid_fraction = static_cast<double>(values.size()) / (side * side);
  if (out.valid_fraction < config_.min_depth_valid_fraction) {
    out.refused = "insufficient_valid_samples";
    return out;
  }
  std::sort(values.begin(), values.end());
  if (percentile(values, 90) - percentile(values, 10) > config_.max_depth_spread_m) {
    out.refused = "mixed_surfaces";
    return out;
  }
  const double centre = depth.at<float>(y, x), middle = median(values);
  const bool centre_valid = std::isfinite(centre) && centre >= config_.min_depth_m && centre <= config_.max_depth_m;
  if (!centre_valid || std::abs(centre - middle) > config_.max_depth_spread_m) {
    out.refused = "invalid_or_inconsistent_center";
    return out;
  }
  out.z = middle;
  return out;
}

PointTracker::Depth PointTracker::depth_of_nearest_cluster(const cv::Mat & depth, int x, int y) const
{
  Depth out;
  const int radius = config_.cluster_radius_px;
  const auto usable = [this](double z) {
      return std::isfinite(z) && z >= config_.min_depth_m && z <= config_.max_depth_m;
    };
  std::vector<double> values;
  for (int row = y - radius; row <= y + radius; ++row) {
    for (int col = x - radius; col <= x + radius; ++col) {
      const double z = depth.at<float>(row, col);
      if (usable(z)) {values.push_back(z);}
    }
  }
  const double centre = depth.at<float>(y, x);
  out.valid_fraction = static_cast<double>(values.size()) / ((2 * radius + 1) * (2 * radius + 1));
  if (!usable(centre)) {
    out.refused = "invalid_or_inconsistent_center";
    return out;
  }
  std::sort(values.begin(), values.end());
  double far_end = values.back();
  for (std::size_t i = 0; i + 1 < values.size(); ++i) {
    if (values[i + 1] - values[i] > config_.cluster_gap_m) {
      far_end = values[i];
      break;
    }
  }
  if (centre > far_end) {
    out.refused = "pixel_not_on_nearest_surface";
    return out;
  }
  // Sky and far ground beside a thin branch are not missing data, so they do not lower the confidence.
  out.valid_fraction = 1.0;
  std::vector<double> near;
  for (int row = y - 1; row <= y + 1; ++row) {
    for (int col = x - 1; col <= x + 1; ++col) {
      const double z = depth.at<float>(row, col);
      if (usable(z) && z <= far_end) {near.push_back(z);}
    }
  }
  out.z = near.size() >= 3 ? median(near) : centre;
  return out;
}

Measurement PointTracker::update(const Frame & frame)
{
  const cv::Mat mask = checked_mask(frame.mask, frame.rgb.size());
  current_camera_ = Camera{frame.camera_matrix, frame.world_from_optical};
  if (lost_ || previous_gray_.empty()) {
    return result("tracking_lost", "explicit_initialization_required");
  }
  const cv::Mat gray = grey(frame.rgb);
  if (gray.size() != previous_gray_.size()) {return lose("image_shape_changed");}
  current_mask_ = mask;
  const Flow flow = track_points(gray);
  if (!flow.refused.empty()) {return lose("optical_flow_failed", flow.refused);}
  const cv::Point2f next = pixel_ + flow.of_pixel;
  if (!(next.x >= 0 && next.x < gray.cols && next.y >= 0 && next.y < gray.rows)) {
    return lose("target_outside_image");
  }
  bool too_few_visible = false;
  const double correlation = appearance(gray, next, too_few_visible);
  if (too_few_visible) {
    lost_ = true;
    Measurement out = result("jaw_mask_occluded", "too_few_unmasked_patch_pixels");
    out.patch_correlation = correlation;
    return out;
  }
  if (correlation < config_.min_patch_correlation) {
    Measurement out = lose("appearance_changed_or_occluded");
    out.patch_correlation = correlation;
    return out;
  }
  previous_gray_ = gray;
  points_ = flow.points;
  pixel_ = next;
  previous_mask_ = mask;
  const Depth at = depth_sample(frame.depth, pixel_);
  // The frame stays the one to track from, also when its depth is refused.
  const auto remember = [&]() {
      if (!lost_ && frame.depth.size() == gray.size() && frame.depth.type() == CV_32FC1) {
        previous_depth_ = frame.depth.clone();
        previous_camera_ = current_camera_;
      }
    };
  if (!at.z) {
    Measurement out = result("invalid_depth", "depth_measurement_rejected");
    out.detail = at.refused;
    out.patch_correlation = correlation;
    remember();
    return out;
  }
  if (!calibration_holds(frame.camera_matrix, frame.world_from_optical)) {
    Measurement out = result("invalid_calibration", "camera calibration is not usable");
    remember();
    return out;
  }
  const cv::Vec3d world = to_world(
    pixel_.x + config_.pixel_centre, pixel_.y + config_.pixel_centre, *at.z, frame.camera_matrix,
    frame.world_from_optical);
  if (last_world_ && cv::norm(world - *last_world_) > config_.max_world_jump_m) {
    Measurement out = lose("world_target_jump_or_wrong_surface");
    out.patch_correlation = correlation;
    return out;
  }
  const double confidence = std::min(1.0, static_cast<double>(points_.size()) / initial_count_) *
    std::max(0.0, correlation) * at.valid_fraction;
  if (confidence < config_.min_confidence) {
    Measurement out = lose("low_confidence");
    out.patch_correlation = correlation;
    return out;
  }
  last_world_ = world;
  Measurement out = result("tracking", "");
  out.target_world_m = world;
  out.confidence = confidence;
  out.patch_correlation = correlation;
  if (config_.replenish_features) {
    const int matched = static_cast<int>(points_.size());
    add_corners(frame.depth, *at.z);
    // As in the default: at least half of the next set are points that were just matched.
    if (config_.dense_points) {add_grid(frame.depth, std::min(initial_count_, 2 * matched));}
  }
  remember();
  return out;
}

}  // namespace pruning_tracker_cpp
