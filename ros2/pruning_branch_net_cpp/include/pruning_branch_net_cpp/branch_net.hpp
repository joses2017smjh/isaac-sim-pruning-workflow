// The branch network of the sibling depth project, run through ONNX Runtime. No ROS in here.
//
// It labels every pixel of a colour picture and its depth as background, trunk, branch, shoot or spur. What goes in is
// prepared exactly as in that project's Python (spur_depth/branches/model.py, prepare_input), because a network is only
// the same network when its input is.
#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace pruning_branch_net_cpp
{
constexpr int kChannels = 5;   // red, green, blue, inverse depth, "there is a depth"
constexpr int kClasses = 5;    // background, trunk, branch, shoot, spur
constexpr int kStride = 32;    // height and width of what the network sees are multiples of this

// The network's input: kChannels planes of rows x cols, padded with zeros below and to the right.
struct Input
{
  std::vector<float> values;
  int rows = 0;
  int cols = 0;
};

// rgb: CV_8UC3 in the order red, green, blue. depth: CV_32FC1 in metres, or empty for none. Throws on anything else.
Input prepare_input(const cv::Mat & rgb, const cv::Mat & depth);

struct Labels
{
  cv::Mat classes;      // CV_8UC1, the most likely class of every pixel
  cv::Mat confidence;   // CV_32FC1, its share of the softmax
};

class BranchNet
{
public:
  // threads: how many the network may use for one picture.
  BranchNet(const std::string & model_path, int threads);
  ~BranchNet();
  BranchNet(BranchNet &&) noexcept;
  BranchNet & operator=(BranchNet &&) noexcept;

  // The raw output, kClasses planes of the padded size.
  std::vector<float> logits(const Input & input) const;
  Labels predict(const cv::Mat & rgb, const cv::Mat & depth) const;

private:
  struct Session;
  std::unique_ptr<Session> session_;
};

// The most likely class and its share, for the first rows x cols pixels of the padded output.
Labels label(const std::vector<float> & logits, int padded_rows, int padded_cols, int rows, int cols);
}  // namespace pruning_branch_net_cpp
