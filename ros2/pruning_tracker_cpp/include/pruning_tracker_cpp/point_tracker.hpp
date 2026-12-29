// The point tracker that follows the spur in the wrist camera, in C++17 with OpenCV.
//
// A port of isaaclab_pruning.perception.tracker_repairs.RepairedTracker (and so of the
// VisualServoTracker below it). Python stays the reference: tools/tracker_parity.py gives
// both the same recorded frames and compares every decision.
//
// Not ported, and refused by validate(): CLAHE preprocessing and the similarity motion model.
#ifndef PRUNING_TRACKER_CPP__POINT_TRACKER_HPP_
#define PRUNING_TRACKER_CPP__POINT_TRACKER_HPP_

#include <array>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace pruning_tracker_cpp
{

constexpr int kPatchSizePx = 13;
constexpr int kPatchElements = kPatchSizePx * kPatchSizePx;

/// The defaults are the Python classes' defaults. The live runs state their own values.
struct TrackerConfig
{
  int roi_half_x_px = 14;
  int roi_half_y_px = 24;
  int max_features = 80;
  int min_features = 4;
  double feature_quality_level = 0.02;
  bool replenish_features = false;
  double max_roundtrip_error_px = 1.0;
  double max_lk_error = 40.0;
  double max_flow_residual_px = 3.0;
  double min_patch_std = 3.0;
  double min_patch_correlation = 0.35;
  double min_confidence = 0.15;
  int depth_radius_px = 2;
  double min_depth_valid_fraction = 0.75;
  double min_depth_m = 0.02;
  double max_depth_m = 5.0;
  double max_depth_spread_m = 0.025;
  double max_world_jump_m = 0.06;
  int min_unmasked_patch_elements = 140;
  // The repairs, all off here as in Python.
  bool motion_prior = false;
  int lk_window_px = 15;
  bool dense_points = false;
  int dense_spacing_px = 4;
  bool nearest_cluster_depth = false;
  int cluster_radius_px = 2;
  double cluster_gap_m = 0.010;
  double pixel_centre = 0.0;
  bool jaw_count_and_match = false;
  int jaw_match_min_elements = 90;
  double jaw_match_min_correlation = 0.90;
  bool exclude_jaw_pixels = false;

  /// Throws std::invalid_argument on a value the Python classes refuse.
  void validate() const;
};

/// One camera frame. ``rgb`` is CV_8UC3, ``depth`` CV_32FC1 (optical Z, metres), and
/// ``mask`` CV_8UC1 with nonzero for the robot's own pixels, or empty for no mask.
struct Frame
{
  cv::Mat rgb;
  cv::Mat depth;
  cv::Matx33d camera_matrix;
  cv::Matx44d world_from_optical;
  cv::Mat mask;
};

struct Measurement
{
  /// Only "tracking" permits motion.
  std::string state;
  /// Why not, in the Python tracker's words. Empty while tracking.
  std::string reason;
  /// Which check of the optical flow or of the depth refused. Empty if neither did.
  std::string detail;
  std::optional<cv::Vec3d> target_world_m;
  cv::Point2f pixel;
  int feature_count = 0;
  double confidence = 0.0;
  double patch_correlation = 0.0;
  bool requires_reinitialize = true;
};

class PointTracker
{
public:
  explicit PointTracker(const TrackerConfig & config = TrackerConfig());

  /// Chooses the points once. Does not authorise any motion.
  Measurement initialize(
    const cv::Mat & rgb, cv::Point2f pixel, const cv::Mat & depth = cv::Mat(),
    const cv::Mat & mask = cv::Mat());

  /// Measures the target in a new frame. A lost tracker stays lost until initialize().
  Measurement update(const Frame & frame);

private:
  struct Camera
  {
    cv::Matx33d matrix;
    cv::Matx44d world_from_optical;
  };
  struct Flow
  {
    std::vector<cv::Point2f> points;
    cv::Point2f of_pixel;
    std::string refused;
  };
  struct Depth
  {
    std::optional<double> z;
    double valid_fraction = 0.0;
    std::string refused;
  };

  Measurement result(const std::string & state, const std::string & reason) const;
  Measurement lose(const std::string & reason, const std::string & detail = "");
  Flow track_points(const cv::Mat & gray) const;
  std::vector<cv::Point2d> predicted(const std::vector<cv::Point2f> & points) const;
  double appearance(const cv::Mat & gray, cv::Point2f next, bool & too_few_visible) const;
  Depth depth_sample(const cv::Mat & depth, cv::Point2f pixel) const;
  Depth depth_in_window(const cv::Mat & depth, int x, int y) const;
  Depth depth_of_nearest_cluster(const cv::Mat & depth, int x, int y) const;
  void add_corners(const cv::Mat & depth, double depth_m);
  void add_grid(const cv::Mat & depth, int most);

  TrackerConfig config_;
  cv::Mat previous_gray_;
  cv::Mat previous_mask_;
  cv::Mat current_mask_;
  cv::Mat previous_depth_;
  std::optional<Camera> previous_camera_;
  std::optional<Camera> current_camera_;
  std::vector<cv::Point2f> points_;
  cv::Point2f pixel_;
  std::optional<cv::Vec3d> last_world_;
  int initial_count_ = 0;
  bool lost_ = true;
};

}  // namespace pruning_tracker_cpp

#endif  // PRUNING_TRACKER_CPP__POINT_TRACKER_HPP_
