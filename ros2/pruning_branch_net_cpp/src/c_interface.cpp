// The network for tools/branch_net_parity.py, through ctypes. Every function returns 0, or -1 with a message.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>

#include "pruning_branch_net_cpp/branch_net.hpp"

namespace net = pruning_branch_net_cpp;

namespace
{
thread_local std::string problem;

template<typename Work>
int guarded(Work && work)
{
  try {
    work();
    return 0;
  } catch (const std::exception & error) {
    problem = error.what();
    return -1;
  }
}

cv::Mat colour(const std::uint8_t * rgb, int rows, int cols)
{
  return {rows, cols, CV_8UC3, const_cast<std::uint8_t *>(rgb)};
}

cv::Mat metres(const float * depth, int rows, int cols)
{
  return depth == nullptr ? cv::Mat() : cv::Mat(rows, cols, CV_32FC1, const_cast<float *>(depth));
}
}  // namespace

extern "C" {
const char * branch_net_problem() {return problem.c_str();}

void * branch_net_open(const char * model_path, int threads)
{
  net::BranchNet * opened = nullptr;
  guarded([&] {opened = new net::BranchNet(model_path, threads);});
  return opened;
}

void branch_net_close(void * handle) {delete static_cast<net::BranchNet *>(handle);}

// input: kChannels planes of the padded size.
int branch_net_prepare(const std::uint8_t * rgb, const float * depth, int rows, int cols, float * input)
{
  return guarded(
    [&] {
      const auto made = net::prepare_input(colour(rgb, rows, cols), metres(depth, rows, cols));
      std::copy(made.values.begin(), made.values.end(), input);
    });
}

// logits: kClasses planes of the padded size. classes and confidence: one plane of rows x cols.
int branch_net_run(
  void * handle, const std::uint8_t * rgb, const float * depth, int rows, int cols, float * logits,
  std::uint8_t * classes, float * confidence)
{
  return guarded(
    [&] {
      const auto & network = *static_cast<net::BranchNet *>(handle);
      const auto input = net::prepare_input(colour(rgb, rows, cols), metres(depth, rows, cols));
      const auto out = network.logits(input);
      std::copy(out.begin(), out.end(), logits);
      const auto labels = net::label(out, input.rows, input.cols, rows, cols);
      labels.classes.copyTo(cv::Mat(rows, cols, CV_8UC1, classes));
      labels.confidence.copyTo(cv::Mat(rows, cols, CV_32FC1, confidence));
    });
}
}
