#include "pruning_branch_net_cpp/branch_net.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <utility>

namespace pruning_branch_net_cpp
{
namespace
{
constexpr std::array<float, 3> kMean{0.485F, 0.456F, 0.406F};
constexpr std::array<float, 3> kDeviation{0.229F, 0.224F, 0.225F};
constexpr float kNearestM = 0.05F;   // a reading closer than this is no reading
constexpr const char * kInputName = "image_and_depth";
constexpr const char * kOutputName = "class_logits";

int padded(int length)
{
  return (length + kStride - 1) / kStride * kStride;
}
}  // namespace

Input prepare_input(const cv::Mat & rgb, const cv::Mat & depth)
{
  if (rgb.empty() || rgb.type() != CV_8UC3) {throw std::invalid_argument("the picture has to be 8-bit colour");}
  if (!depth.empty() && (depth.type() != CV_32FC1 || depth.size() != rgb.size())) {
    throw std::invalid_argument("the depth has to be 32-bit float and as large as the picture");
  }
  Input out;
  out.rows = padded(rgb.rows);
  out.cols = padded(rgb.cols);
  const std::size_t plane = static_cast<std::size_t>(out.rows) * static_cast<std::size_t>(out.cols);
  out.values.assign(plane * kChannels, 0.0F);
  for (int y = 0; y < rgb.rows; ++y) {
    const auto * colours = rgb.ptr<cv::Vec3b>(y);
    const float * metres = depth.empty() ? nullptr : depth.ptr<float>(y);
    const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(out.cols);
    for (int x = 0; x < rgb.cols; ++x) {
      const std::size_t at = row + static_cast<std::size_t>(x);
      for (std::size_t c = 0; c < 3; ++c) {
        out.values[c * plane + at] =
          (static_cast<float>(colours[x][static_cast<int>(c)]) / 255.0F - kMean[c]) / kDeviation[c];
      }
      if (metres != nullptr && std::isfinite(metres[x]) && metres[x] > kNearestM) {
        out.values[3 * plane + at] = 1.0F / metres[x];
        out.values[4 * plane + at] = 1.0F;
      }
    }
  }
  return out;
}

Labels label(const std::vector<float> & logits, int padded_rows, int padded_cols, int rows, int cols)
{
  const std::size_t plane = static_cast<std::size_t>(padded_rows) * static_cast<std::size_t>(padded_cols);
  if (rows > padded_rows || cols > padded_cols || logits.size() != plane * kClasses) {
    throw std::invalid_argument("the network's output does not have the size of its input");
  }
  Labels out{cv::Mat(rows, cols, CV_8UC1), cv::Mat(rows, cols, CV_32FC1)};
  for (int y = 0; y < rows; ++y) {
    for (int x = 0; x < cols; ++x) {
      const std::size_t at = static_cast<std::size_t>(y) * static_cast<std::size_t>(padded_cols) +
        static_cast<std::size_t>(x);
      std::size_t best = 0;
      for (std::size_t c = 1; c < kClasses; ++c) {
        if (logits[c * plane + at] > logits[best * plane + at]) {best = c;}
      }
      const float highest = logits[best * plane + at];
      float sum = 0.0F;
      for (std::size_t c = 0; c < kClasses; ++c) {sum += std::exp(logits[c * plane + at] - highest);}
      out.classes.at<std::uint8_t>(y, x) = static_cast<std::uint8_t>(best);
      out.confidence.at<float>(y, x) = 1.0F / sum;
    }
  }
  return out;
}

struct BranchNet::Session
{
  Session(const std::string & model_path, int threads)
  : environment(ORT_LOGGING_LEVEL_WARNING, "branch_net"), session(nullptr)
  {
    if (threads < 1) {throw std::invalid_argument("threads has to be at least 1");}
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session = Ort::Session(environment, model_path.c_str(), options);
    // A model with other names, or another number of planes, is another model.
    Ort::AllocatorWithDefaultOptions allocator;
    if (session.GetInputCount() != 1 || session.GetOutputCount() < 1 ||
      std::string(session.GetInputNameAllocated(0, allocator).get()) != kInputName ||
      std::string(session.GetOutputNameAllocated(0, allocator).get()) != kOutputName)
    {
      throw std::invalid_argument(model_path + " is not a branch network: it needs the input " + kInputName +
        " and the output " + kOutputName);
    }
  }

  Ort::Env environment;
  Ort::Session session;
};

BranchNet::BranchNet(const std::string & model_path, int threads)
: session_(std::make_unique<Session>(model_path, threads)) {}
BranchNet::~BranchNet() = default;
BranchNet::BranchNet(BranchNet &&) noexcept = default;
BranchNet & BranchNet::operator=(BranchNet &&) noexcept = default;

std::vector<float> BranchNet::logits(const Input & input) const
{
  const std::array<std::int64_t, 4> shape{1, kChannels, input.rows, input.cols};
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  // ONNX Runtime takes a pointer to non-const and does not write to an input.
  auto * values = const_cast<float *>(input.values.data());
  const Ort::Value given = Ort::Value::CreateTensor<float>(
    memory, values, input.values.size(), shape.data(), shape.size());
  const auto out = session_->session.Run(Ort::RunOptions{nullptr}, &kInputName, &given, 1, &kOutputName, 1);
  const auto info = out.front().GetTensorTypeAndShapeInfo();
  if (info.GetShape() != std::vector<std::int64_t>{1, kClasses, input.rows, input.cols}) {
    throw std::runtime_error("the network's output does not have the size of its input");
  }
  const auto * first = out.front().GetTensorData<float>();
  return {first, first + info.GetElementCount()};
}

Labels BranchNet::predict(const cv::Mat & rgb, const cv::Mat & depth) const
{
  const Input input = prepare_input(rgb, depth);
  return label(logits(input), input.rows, input.cols, rgb.rows, rgb.cols);
}
}  // namespace pruning_branch_net_cpp
