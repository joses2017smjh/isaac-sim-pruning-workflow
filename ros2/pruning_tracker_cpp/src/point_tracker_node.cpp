// The point tracker as a ROS 2 node: pictures, depth and camera pose in, a target estimate out.
//
// It is given the spur's pixel once, as a parameter, and starts from the first complete bundle. A bundle is the
// colour picture, the depth picture, the camera's calibration and its pose, all with the same stamp. Bundles are
// measured in the order of their stamps, each once; an incomplete one is dropped when a later one is complete.
//
// The estimate is offered on its own topic by default, beside the one of the Python controller. The node has no
// knowledge of the jaw's own pixels, so it runs without that mask.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <limits>
#include <map>
#include <memory>
#include <pruning_sil_msgs/msg/target_estimate.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pruning_tracker_cpp/config_by_name.hpp"
#include "pruning_tracker_cpp/point_tracker.hpp"

namespace pruning_tracker_cpp
{
using geometry_msgs::msg::PoseStamped;
using pruning_sil_msgs::msg::TargetEstimate;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::Image;

class PointTrackerNode : public rclcpp::Node
{
public:
  PointTrackerNode()
  : Node("point_tracker_node")
  {
    TrackerConfig config;
    for (const std::string & name : config_names()) {
      set_by_name(config, name, declare_parameter<double>("tracker." + name, get_by_name(config, name)));
    }
    tracker_ = std::make_unique<PointTracker>(config);
    seed_ = numbers("seed_pixel", 2);
    axis_ = numbers("target_axis", 3);
    target_id_ = declare_parameter<std::string>("target_id", "");
    radius_m_ = declare_parameter<double>("target_radius_m", std::numeric_limits<double>::quiet_NaN());
    if (target_id_.empty()) {throw std::invalid_argument("target_id is required");}
    const auto reliable = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
    estimate_ = create_publisher<TargetEstimate>(
      declare_parameter<std::string>("output_topic", "/pruning/perception/target_cpp"), reliable);
    rgb_ = create_subscription<Image>(
      "/pruning/wrist/image_raw", reliable,
      [this](Image::ConstSharedPtr m) {take(m->header.stamp, [&](Bundle & b) {b.rgb = m;});});
    depth_ = create_subscription<Image>(
      "/pruning/wrist/depth", reliable,
      [this](Image::ConstSharedPtr m) {take(m->header.stamp, [&](Bundle & b) {b.depth = m;});});
    info_ = create_subscription<CameraInfo>(
      "/pruning/wrist/camera_info", reliable,
      [this](CameraInfo::ConstSharedPtr m) {take(m->header.stamp, [&](Bundle & b) {b.info = m;});});
    pose_ = create_subscription<PoseStamped>(
      "/pruning/wrist/camera_pose", reliable,
      [this](PoseStamped::ConstSharedPtr m) {take(m->header.stamp, [&](Bundle & b) {b.pose = m;});});
  }

  ~PointTrackerNode() override
  {
    if (milliseconds_.empty()) {return;}
    std::sort(milliseconds_.begin(), milliseconds_.end());
    const auto at = [this](double share) {
        return milliseconds_[static_cast<std::size_t>(share * static_cast<double>(milliseconds_.size() - 1))];
      };
    RCLCPP_INFO(
      get_logger(), "measured %zu frames; from complete bundle to estimate: median %.2f ms, 95%% %.2f ms, most %.2f ms",
      milliseconds_.size(), at(0.5), at(0.95), milliseconds_.back());
  }

private:
  static constexpr std::size_t kMostWaiting = 10;

  struct Bundle
  {
    Image::ConstSharedPtr rgb, depth;
    CameraInfo::ConstSharedPtr info;
    PoseStamped::ConstSharedPtr pose;
    const char * missing() const
    {
      return !rgb ? "picture" : !depth ? "depth" : !info ? "calibration" : !pose ? "camera pose" : nullptr;
    }
  };

  std::vector<double> numbers(const std::string & name, std::size_t count)
  {
    auto values = declare_parameter<std::vector<double>>(name, std::vector<double>{});
    if (values.size() != count) {
      throw std::invalid_argument(name + " needs " + std::to_string(count) + " numbers");
    }
    return values;
  }

  void take(const builtin_interfaces::msg::Time & stamp, const std::function<void(Bundle &)> & store)
  {
    const std::int64_t at = rclcpp::Time(stamp).nanoseconds();
    if (at <= measured_ns_) {return;}
    Bundle & bundle = pending_[at];
    store(bundle);
    if (bundle.missing()) {
      if (pending_.size() > kMostWaiting) {
        // One part has stopped coming. Without this every picture since then would be kept.
        const Bundle & oldest = pending_.begin()->second;
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 1000, "no %s for %zu bundles; dropping the oldest", oldest.missing(),
          pending_.size());
        pending_.erase(pending_.begin());
      }
      return;
    }
    const Bundle ready = bundle;
    pending_.erase(pending_.begin(), pending_.upper_bound(at));
    measured_ns_ = at;
    const auto start = std::chrono::steady_clock::now();
    measure(ready);
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
    milliseconds_.push_back(took.count());
  }

  static cv::Mat picture(const Image & message, const std::string & encoding, int type)
  {
    if (message.encoding != encoding || message.is_bigendian) {
      throw std::invalid_argument("expected " + encoding + ", got " + message.encoding);
    }
    const int rows = static_cast<int>(message.height), cols = static_cast<int>(message.width);
    const std::size_t step = message.step, needed = static_cast<std::size_t>(cols * CV_ELEM_SIZE(type));
    if (step < needed || message.data.size() < step * message.height) {
      throw std::invalid_argument("a picture is shorter than it says");
    }
    // Read only: the tracker copies what it keeps.
    return cv::Mat(rows, cols, type, const_cast<unsigned char *>(message.data.data()), message.step);
  }

  static cv::Matx44d matrix_of(const geometry_msgs::msg::Pose & pose)
  {
    const auto & q = pose.orientation;
    const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    const double w = q.w / n, x = q.x / n, y = q.y / n, z = q.z / n;
    return cv::Matx44d(
      1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), pose.position.x,
      2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), pose.position.y,
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y), pose.position.z, 0, 0, 0, 1);
  }

  void measure(const Bundle & bundle)
  {
    Measurement seen;
    try {
      Frame frame;
      frame.rgb = picture(*bundle.rgb, "rgb8", CV_8UC3);
      frame.depth = picture(*bundle.depth, "32FC1", CV_32FC1);
      frame.camera_matrix = cv::Matx33d(bundle.info->k.data());
      frame.world_from_optical = matrix_of(bundle.pose->pose);
      if (!started_) {
        const cv::Point2f pixel(static_cast<float>(seed_[0]), static_cast<float>(seed_[1]));
        seen = tracker_->initialize(frame.rgb, pixel, frame.depth);
        started_ = true;
        RCLCPP_INFO(get_logger(), "start: %s %s", seen.state.c_str(), seen.detail.c_str());
      }
      seen = tracker_->update(frame);
    } catch (const std::exception & problem) {
      // A picture that cannot be used gives an invalid estimate, not a missing one.
      seen = Measurement();
      seen.state = "invalid_input";
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "%s", problem.what());
    }
    TargetEstimate out;
    out.header.stamp = bundle.rgb->header.stamp;
    out.header.frame_id = bundle.pose->header.frame_id;
    out.observation_stamp = bundle.rgb->header.stamp;
    out.target_id = target_id_;
    out.target_semantic = "spur";
    out.vision_valid = seen.state == "tracking" && seen.target_world_m;
    out.vision_source = "live";
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const cv::Vec3d at = out.vision_valid ? *seen.target_world_m : cv::Vec3d(nan, nan, nan);
    out.position.x = at[0];
    out.position.y = at[1];
    out.position.z = at[2];
    out.axis.x = axis_[0];
    out.axis.y = axis_[1];
    out.axis.z = axis_[2];
    out.radius_m = radius_m_;
    out.tracker_state = seen.state;
    estimate_->publish(out);
  }

  std::unique_ptr<PointTracker> tracker_;
  std::vector<double> seed_, axis_;
  std::string target_id_;
  double radius_m_ = 0.0;
  bool started_ = false;
  std::int64_t measured_ns_ = -1;
  std::map<std::int64_t, Bundle> pending_;
  std::vector<double> milliseconds_;
  rclcpp::Publisher<TargetEstimate>::SharedPtr estimate_;
  rclcpp::Subscription<Image>::SharedPtr rgb_, depth_;
  rclcpp::Subscription<CameraInfo>::SharedPtr info_;
  rclcpp::Subscription<PoseStamped>::SharedPtr pose_;
};
}  // namespace pruning_tracker_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    rclcpp::spin(std::make_shared<pruning_tracker_cpp::PointTrackerNode>());
  } catch (const std::exception & problem) {
    RCLCPP_FATAL(rclcpp::get_logger("point_tracker_node"), "%s", problem.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
