// The branch network as a ROS 2 node: the wrist picture and its depth in, a label for every pixel out.
//
// Labels are a mono8 picture with the stamp and frame of the colour picture: 0 background, 1 trunk, 2 branch, 3 shoot,
// 4 spur. It answers the newest pair of picture and depth with the same stamp. If the network is slower than the
// camera, pairs in between are left out and counted, so an answer is never about an old queue.
//
// Nothing listens to the labels yet. They do not steer the arm and the safety gate does not read them.
#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pruning_branch_net_cpp/branch_net.hpp"

namespace pruning_branch_net_cpp
{
using sensor_msgs::msg::Image;

class BranchNetNode : public rclcpp::Node
{
public:
  BranchNetNode()
  : Node("branch_net_node")
  {
    const auto model = declare_parameter<std::string>("model_path", "");
    if (model.empty()) {throw std::invalid_argument("model_path is required");}
    network_ = std::make_unique<BranchNet>(model, static_cast<int>(declare_parameter<int>("threads", 4)));
    // Depth 1: while one picture is being labelled, only the newest of the others is kept.
    const auto newest = rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
    labels_ = create_publisher<Image>(
      declare_parameter<std::string>("output_topic", "/pruning/perception/branch_labels"), newest);
    // A reliable subscription gets nothing from a camera driver that only offers best effort (ROS warns about it). A
    // best-effort one gets both, and loses some: 3 of 24 pairs of 480 by 320 pictures on one machine.
    auto pictures = newest;
    if (!declare_parameter<bool>("reliable_pictures", true)) {pictures.best_effort();}
    rgb_ = create_subscription<Image>(
      "/pruning/wrist/image_raw", pictures, [this](Image::ConstSharedPtr m) {take(m, &Pair::rgb);});
    depth_ = create_subscription<Image>(
      "/pruning/wrist/depth", pictures, [this](Image::ConstSharedPtr m) {take(m, &Pair::depth);});
  }

  ~BranchNetNode() override
  {
    if (milliseconds_.empty()) {return;}
    std::sort(milliseconds_.begin(), milliseconds_.end());
    const auto at = [this](double share) {
        return milliseconds_[static_cast<std::size_t>(share * static_cast<double>(milliseconds_.size() - 1))];
      };
    RCLCPP_INFO(
      get_logger(), "labelled %zu pictures, left out %zu; from pair to labels: median %.1f ms, 95%% %.1f ms, "
      "most %.1f ms", milliseconds_.size(), left_out_, at(0.5), at(0.95), milliseconds_.back());
  }

private:
  static constexpr std::size_t kMostWaiting = 4;

  struct Pair
  {
    Image::ConstSharedPtr rgb, depth;
  };

  void take(const Image::ConstSharedPtr & message, Image::ConstSharedPtr Pair::* part)
  {
    const std::int64_t at = rclcpp::Time(message->header.stamp).nanoseconds();
    if (at <= answered_ns_) {return;}
    pending_[at].*part = message;
    if (!pending_[at].rgb || !pending_[at].depth) {
      while (pending_.size() > kMostWaiting) {
        pending_.erase(pending_.begin());
        ++left_out_;
      }
      return;
    }
    const Pair ready = pending_[at];
    left_out_ += static_cast<std::size_t>(std::distance(pending_.begin(), pending_.find(at)));
    pending_.erase(pending_.begin(), pending_.upper_bound(at));
    answered_ns_ = at;
    const auto start = std::chrono::steady_clock::now();
    try {
      answer(ready);
    } catch (const std::invalid_argument & error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "no labels for this picture: %s", error.what());
      return;
    }
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
    milliseconds_.push_back(took.count());
  }

  static cv::Mat view(const Image & message, const std::string & encoding, int type)
  {
    if (message.encoding != encoding || message.is_bigendian) {
      throw std::invalid_argument("expected " + encoding + ", got " + message.encoding);
    }
    const std::size_t needed = static_cast<std::size_t>(message.width) * static_cast<std::size_t>(CV_ELEM_SIZE(type));
    if (message.width == 0 || message.step < needed ||
      message.data.size() < static_cast<std::size_t>(message.step) * message.height)
    {
      throw std::invalid_argument("a picture is shorter than it says");
    }
    return {static_cast<int>(message.height), static_cast<int>(message.width), type,
      const_cast<std::uint8_t *>(message.data.data()), message.step};
  }

  void answer(const Pair & pair)
  {
    const Labels labels = network_->predict(view(*pair.rgb, "rgb8", CV_8UC3), view(*pair.depth, "32FC1", CV_32FC1));
    Image out;
    out.header = pair.rgb->header;
    out.height = pair.rgb->height;
    out.width = pair.rgb->width;
    out.encoding = "mono8";
    out.step = out.width;
    out.data.assign(labels.classes.datastart, labels.classes.dataend);
    labels_->publish(std::move(out));
  }

  std::unique_ptr<BranchNet> network_;
  rclcpp::Publisher<Image>::SharedPtr labels_;
  rclcpp::Subscription<Image>::SharedPtr rgb_, depth_;
  std::map<std::int64_t, Pair> pending_;
  std::int64_t answered_ns_ = -1;
  std::size_t left_out_ = 0;
  std::vector<double> milliseconds_;
};
}  // namespace pruning_branch_net_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    rclcpp::spin(std::make_shared<pruning_branch_net_cpp::BranchNetNode>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("branch_net_node"), "%s", error.what());
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
