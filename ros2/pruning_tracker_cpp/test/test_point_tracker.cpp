// The tracker on made-up pictures with a known answer. Parity with Python on recorded runs is
// tools/tracker_parity.py; these tests need no Python and no recording.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <opencv2/imgproc.hpp>

#include "pruning_tracker_cpp/config_by_name.hpp"
#include "pruning_tracker_cpp/point_tracker.hpp"

namespace tracker = pruning_tracker_cpp;

namespace
{
constexpr int kRows = 160, kCols = 240;
constexpr double kFocal = 400.0, kWall = 0.30;

tracker::TrackerConfig settings()
{
  tracker::TrackerConfig config;
  config.depth_radius_px = 1;
  config.feature_quality_level = 0.005;
  config.replenish_features = true;
  return config;
}

tracker::TrackerConfig repaired()
{
  tracker::TrackerConfig config = settings();
  config.motion_prior = config.dense_points = config.nearest_cluster_depth = true;
  config.pixel_centre = 0.5;
  return config;
}

/// A camera moved to the right by ``shift`` metres in front of a flat, speckled wall.
tracker::Frame wall(double shift, std::uint64_t seed = 1)
{
  cv::RNG rng(seed);
  cv::Mat coarse(60, 90, CV_32F), texture, picture;
  rng.fill(coarse, cv::RNG::UNIFORM, 0, 255);
  cv::resize(coarse, texture, cv::Size(900, 600), 0, 0, cv::INTER_CUBIC);
  cv::GaussianBlur(texture, texture, cv::Size(0, 0), 2);
  const cv::Matx23d move(1, 0, 200 + kFocal * shift / kWall, 0, 1, 200);
  cv::warpAffine(texture, picture, move, cv::Size(kCols, kRows), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
  picture.convertTo(picture, CV_8U);
  tracker::Frame frame;
  cv::cvtColor(picture, frame.rgb, cv::COLOR_GRAY2RGB);
  frame.depth = cv::Mat(kRows, kCols, CV_32F, cv::Scalar(kWall));
  frame.camera_matrix = cv::Matx33d(kFocal, 0, 120, 0, kFocal, 80, 0, 0, 1);
  frame.world_from_optical = cv::Matx44d::eye();
  frame.world_from_optical(0, 3) = shift;
  return frame;
}

tracker::PointTracker started(const tracker::TrackerConfig & config, const tracker::Frame & first)
{
  tracker::PointTracker out(config);
  EXPECT_EQ(out.initialize(first.rgb, {130.0F, 90.0F}, first.depth, first.mask).state, "initialized");
  return out;
}
}  // namespace

TEST(PointTracker, FollowsAPointOnTheWall)
{
  for (const auto & config : {settings(), repaired()}) {
    auto one = started(config, wall(0));
    const double centre = config.pixel_centre;
    const cv::Vec3d truth((130 + centre - 120) * kWall / kFocal, (90 + centre - 80) * kWall / kFocal, kWall);
    for (int k = 0; k < 6; ++k) {
      const auto seen = one.update(wall(0.002 * k));
      ASSERT_EQ(seen.state, "tracking") << seen.reason << " " << seen.detail;
      ASSERT_TRUE(seen.target_world_m);
      EXPECT_LT(cv::norm(*seen.target_world_m - truth), 0.0003);
      EXPECT_GT(seen.confidence, 0.5);
    }
  }
}

TEST(PointTracker, TheCamerasOwnMotionCarriesItOverAJump)
{
  auto plain = started(settings(), wall(0)), helped = started(repaired(), wall(0));
  EXPECT_EQ(plain.update(wall(0)).state, "tracking");
  EXPECT_EQ(helped.update(wall(0)).state, "tracking");
  EXPECT_NE(plain.update(wall(0.045)).state, "tracking");
  EXPECT_EQ(helped.update(wall(0.045)).state, "tracking");
}

TEST(PointTracker, ALostTrackerStaysLostAndGivesNoTarget)
{
  auto one = started(repaired(), wall(0));
  EXPECT_EQ(one.update(wall(0)).state, "tracking");
  const auto other_picture = one.update(wall(0, 99));
  EXPECT_EQ(other_picture.state, "tracking_lost");
  EXPECT_FALSE(other_picture.target_world_m);
  EXPECT_TRUE(other_picture.requires_reinitialize);
  const auto after = one.update(wall(0));
  EXPECT_EQ(after.state, "tracking_lost");
  EXPECT_EQ(after.reason, "explicit_initialization_required");
  EXPECT_FALSE(after.target_world_m);
}

TEST(PointTracker, MissingDepthGivesNoTargetAndMayRecover)
{
  auto one = started(repaired(), wall(0));
  auto blind = wall(0);
  blind.depth = std::numeric_limits<float>::quiet_NaN();
  const auto without = one.update(blind);
  EXPECT_EQ(without.state, "invalid_depth");
  EXPECT_FALSE(without.target_world_m);
  EXPECT_FALSE(without.requires_reinitialize);
  EXPECT_EQ(one.update(wall(0)).state, "tracking");
}

TEST(PointTracker, TheJawsPixelsStopItUnlessTheRestStillMatches)
{
  auto config = repaired();
  auto covered = wall(0);
  covered.mask = cv::Mat::zeros(kRows, kCols, CV_8U);
  covered.mask(cv::Rect(0, 0, 130, kRows)) = 255;  // half of the patch at column 130
  auto by_count = started(config, wall(0));
  const auto stopped = by_count.update(covered);
  EXPECT_EQ(stopped.state, "jaw_mask_occluded");
  EXPECT_FALSE(stopped.target_world_m);
  config.jaw_count_and_match = true;
  config.jaw_match_min_elements = 30;
  config.jaw_match_min_correlation = 0.86;
  EXPECT_EQ(started(config, wall(0)).update(covered).state, "tracking");
  config.jaw_match_min_elements = 120;
  EXPECT_EQ(started(config, wall(0)).update(covered).state, "jaw_mask_occluded");
}

TEST(PointTracker, APointUnderTheJawIsCoveredAndNotAtTheJawsDistance)
{
  auto config = repaired();
  config.jaw_count_and_match = true;
  config.jaw_match_min_elements = 30;
  config.jaw_match_min_correlation = 0.86;
  auto covered = wall(0);
  covered.mask = cv::Mat::zeros(kRows, kCols, CV_8U);
  const cv::Rect jaw(0, 90, kCols, kRows - 90);  // from the tracked pixel's row on
  covered.mask(jaw) = 255;
  covered.depth(jaw) = 0.9F * static_cast<float>(kWall);
  const auto fooled = started(config, wall(0)).update(covered);
  ASSERT_EQ(fooled.state, "tracking");
  EXPECT_NEAR((*fooled.target_world_m)[2], 0.9 * kWall, 1e-6);
  config.exclude_jaw_pixels = true;
  const auto seen = started(config, wall(0)).update(covered);
  EXPECT_EQ(seen.state, "jaw_mask_occluded");
  EXPECT_FALSE(seen.target_world_m);
  // Two rows further down the point is free, and the jaw in its window is not read.
  covered.mask(cv::Rect(0, 90, kCols, 2)) = 0;
  covered.depth(cv::Rect(0, 90, kCols, 2)) = kWall;
  const auto beside = started(config, wall(0)).update(covered);
  ASSERT_EQ(beside.state, "tracking");
  EXPECT_NEAR((*beside.target_world_m)[2], kWall, 1e-6);
  config.exclude_jaw_pixels = false;
  EXPECT_EQ(started(config, wall(0)).update(covered).detail, "pixel_not_on_nearest_surface");
}

TEST(PointTracker, ReadsTheNearSurfaceAtAThinBranchsEdge)
{
  auto scene = wall(0);
  scene.depth(cv::Rect(133, 0, kCols - 133, kRows)) = 2.0;  // far ground from column 133 on
  auto near_surface = repaired();
  near_surface.cluster_radius_px = 4;
  auto window = settings();
  window.depth_radius_px = 4;
  const auto seen = started(near_surface, scene).update(scene);
  ASSERT_EQ(seen.state, "tracking");
  EXPECT_NEAR((*seen.target_world_m)[2], kWall, 1e-6);
  tracker::PointTracker default_rule(window);
  EXPECT_EQ(default_rule.initialize(scene.rgb, {130.0F, 90.0F}, scene.depth).detail, "mixed_surfaces");
}

TEST(PointTracker, RefusesSettingsAndPicturesItCannotUse)
{
  tracker::TrackerConfig config;
  config.min_features = 2;
  EXPECT_THROW(tracker::PointTracker{config}, std::invalid_argument);
  config = tracker::TrackerConfig();
  config.pixel_centre = 0.25;
  EXPECT_THROW(tracker::PointTracker{config}, std::invalid_argument);
  tracker::PointTracker one{tracker::TrackerConfig()};
  EXPECT_THROW(one.initialize(cv::Mat(kRows, kCols, CV_8UC1), {1, 1}), std::invalid_argument);
  EXPECT_THROW(one.initialize(wall(0).rgb, {-1, 1}), std::invalid_argument);
  auto wrong = wall(0);
  wrong.world_from_optical(0, 0) = -1;  // a reflection
  EXPECT_EQ(started(settings(), wall(0)).update(wrong).state, "invalid_calibration");
}

TEST(ConfigByName, EveryNameSetsItsOwnField)
{
  const tracker::TrackerConfig before;
  EXPECT_EQ(tracker::config_names().size(), 31U);
  for (const auto & name : tracker::config_names()) {
    tracker::TrackerConfig config;
    const double old = tracker::get_by_name(before, name), value = old == 0.0 ? 1.0 : 2.0 * old;
    tracker::set_by_name(config, name, value);
    for (const auto & other : tracker::config_names()) {
      EXPECT_EQ(tracker::get_by_name(config, other), other == name ? value : tracker::get_by_name(before, other));
    }
  }
  tracker::TrackerConfig config;
  EXPECT_THROW(tracker::set_by_name(config, "min_feature", 4), std::invalid_argument);
  EXPECT_THROW(tracker::set_by_name(config, "min_features", 4.5), std::invalid_argument);
}
