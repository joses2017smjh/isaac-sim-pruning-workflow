// The network's input and labels, and a tiny model with the real one's names and planes (tools/branch_net_parity.py).
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "pruning_branch_net_cpp/branch_net.hpp"

namespace net = pruning_branch_net_cpp;

TEST(BranchNet, PreparesItsInputAsInPython)
{
  cv::Mat rgb(2, 3, CV_8UC3, cv::Scalar(255, 0, 128));
  cv::Mat depth = (cv::Mat_<float>(2, 3) << 0.4F, 0.0F, 0.05F, 2.0F, std::numeric_limits<float>::quiet_NaN(),
    std::numeric_limits<float>::infinity());
  const auto input = net::prepare_input(rgb, depth);
  ASSERT_EQ(input.rows, 32);
  ASSERT_EQ(input.cols, 32);
  ASSERT_EQ(input.values.size(), 5U * 32U * 32U);
  const auto at = [&](std::size_t plane, std::size_t y, std::size_t x) {
      return input.values[plane * 32 * 32 + y * 32 + x];
    };
  EXPECT_NEAR(at(0, 0, 0), (1.0 - 0.485) / 0.229, 1e-6);
  EXPECT_NEAR(at(1, 0, 0), (0.0 - 0.456) / 0.224, 1e-6);
  EXPECT_NEAR(at(2, 1, 2), (128.0 / 255.0 - 0.406) / 0.225, 1e-6);
  EXPECT_FLOAT_EQ(at(3, 0, 0), 2.5F);
  EXPECT_FLOAT_EQ(at(4, 0, 0), 1.0F);
  EXPECT_FLOAT_EQ(at(3, 1, 0), 0.5F);
  // No reading, one at the limit, not a number, and endless: all "no depth".
  for (const auto & [y, x] : std::vector<std::pair<std::size_t, std::size_t>>{{0, 1}, {0, 2}, {1, 1}, {1, 2}}) {
    EXPECT_EQ(at(3, y, x), 0.0F);
    EXPECT_EQ(at(4, y, x), 0.0F);
  }
  // The padding is zero in every plane.
  for (std::size_t plane = 0; plane < 5; ++plane) {
    EXPECT_EQ(at(plane, 2, 0), 0.0F);
    EXPECT_EQ(at(plane, 0, 3), 0.0F);
  }
}

TEST(BranchNet, RefusesPicturesItWasNotMadeFor)
{
  const cv::Mat rgb(4, 4, CV_8UC3, cv::Scalar::all(0));
  EXPECT_THROW(net::prepare_input(cv::Mat(), cv::Mat()), std::invalid_argument);
  EXPECT_THROW(net::prepare_input(cv::Mat(4, 4, CV_8UC1), cv::Mat()), std::invalid_argument);
  EXPECT_THROW(net::prepare_input(rgb, cv::Mat(4, 5, CV_32FC1)), std::invalid_argument);
  EXPECT_THROW(net::prepare_input(rgb, cv::Mat(4, 4, CV_16UC1)), std::invalid_argument);
  EXPECT_NO_THROW(net::prepare_input(rgb, cv::Mat()));
}

TEST(BranchNet, NamesTheMostLikelyClassAndItsShare)
{
  // Two by two, padded to two by three: the last column must not be read.
  std::vector<float> logits(5 * 6, 0.0F);
  logits[4 * 6 + 0] = std::log(4.0F);     // spur, 4 / (4 + 1 + 1 + 1 + 1)
  logits[2 * 6 + 4] = 100.0F;             // branch, all but certain
  for (std::size_t c = 0; c < 5; ++c) {logits[c * 6 + 2] = 1000.0F * static_cast<float>(c);}
  const auto labels = net::label(logits, 2, 3, 2, 2);
  EXPECT_EQ(labels.classes.at<std::uint8_t>(0, 0), 4);
  EXPECT_NEAR(labels.confidence.at<float>(0, 0), 0.5, 1e-6);
  EXPECT_EQ(labels.classes.at<std::uint8_t>(1, 1), 2);
  EXPECT_NEAR(labels.confidence.at<float>(1, 1), 1.0, 1e-6);
  EXPECT_EQ(labels.classes.at<std::uint8_t>(0, 1), 0);   // a tie goes to the first class, as in NumPy
  EXPECT_NEAR(labels.confidence.at<float>(0, 1), 0.2, 1e-6);
  EXPECT_THROW(net::label(logits, 2, 2, 2, 2), std::invalid_argument);
}

TEST(BranchNet, RunsAModelOfAnySizeAndGivesThePictureBack)
{
  const net::BranchNet network(TINY_MODEL, 1);
  for (const auto & size : {cv::Size(48, 32), cv::Size(50, 40)}) {
    const cv::Mat rgb(size, CV_8UC3, cv::Scalar(10, 200, 30)), depth(size, CV_32FC1, cv::Scalar(0.5));
    const auto labels = network.predict(rgb, depth);
    EXPECT_EQ(labels.classes.size(), size);
    EXPECT_EQ(labels.confidence.size(), size);
  }
}

TEST(BranchNet, RefusesAnythingThatIsNotABranchNetwork)
{
  EXPECT_ANY_THROW(net::BranchNet("/nowhere/model.onnx", 1));
  EXPECT_THROW(net::BranchNet(TINY_MODEL, 0), std::invalid_argument);
}
