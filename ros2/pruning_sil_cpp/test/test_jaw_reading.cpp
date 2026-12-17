// The ranged jaw reading in the C++ gate.
//
// The fixture (test/jaw_reading_fixture.txt) holds recorded jaw-range readings with the
// exact answer of the ranged rule registered on November 25, 2026, at the registered 6 mm
// centre limit and at 8 mm (the default since December 16). tools/build_jaw_reading_fixture.py builds
// it, and tests/test_jaw_reading_gate.py holds the Python gate to the same file, so both
// gates are checked against the rule rather than against each other.

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pruning_sil_cpp/safety_gates.hpp"

namespace
{

using pruning_sil_cpp::CutConfig;
using pruning_sil_cpp::CutObservation;
using pruning_sil_cpp::GateInputs;
using pruning_sil_cpp::JawBeamKind;
using pruning_sil_cpp::JawRanges;
using pruning_sil_cpp::JawReadingConfig;
using pruning_sil_cpp::SafetyGate;
using pruning_sil_cpp::jaw_beam_kind;
using pruning_sil_cpp::jaw_ranges_usable;
using pruning_sil_cpp::kMinimumClearanceM;
using pruning_sil_cpp::read_jaw_ranges;

constexpr double kGap = 0.032;
constexpr double kRadius = 0.005;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

JawReadingConfig limit(double centre_max_m)
{
  JawReadingConfig config;
  config.centre_max_m = centre_max_m;
  return config;
}

JawRanges ranges(std::vector<double> near_m, std::vector<double> far_m, double gap_m = kGap)
{
  JawRanges out;
  out.gap_m = gap_m;
  out.near_m = std::move(near_m);
  out.far_m = std::move(far_m);
  return out;
}

const JawRanges kSpur = ranges({0.011, 0.011, -1.0}, {0.011, 0.011, -1.0});
const JawRanges kEmpty = ranges({-1.0, -1.0, -1.0}, {-1.0, -1.0, -1.0});
const JawRanges kOtherWood = ranges({0.011, 0.011, 0.002}, {0.011, 0.011, 0.026});

CutConfig demo_config()
{
  CutConfig config;
  config.selected_target_id = "tree0_SPUR_component_530";
  return config;
}

GateInputs clear_inputs(std::optional<JawRanges> jaw = std::nullopt)
{
  GateInputs inputs;
  inputs.tof_ranges.assign(128, 0.3);
  inputs.tof_valid.assign(128, true);
  CutObservation & o = inputs.observation;
  o.time_s = 5.0;
  o.vision_timestamp_s = 5.0;
  o.target_id = "tree0_SPUR_component_530";
  o.target_semantic = "branch";
  o.vision_valid = true;
  o.target_position_w = {0.25, 0.63, 0.81};
  o.target_axis_w = {0.0, 0.0, 1.0};
  o.target_radius_m = kRadius;
  o.mouth_position_w = {0.252, 0.63, 0.81};
  o.cutter_closing_axis_w = {1.0, 0.0, 0.0};
  inputs.jaw_ranges = std::move(jaw);
  return inputs;
}

SafetyGate ranged_gate(JawReadingConfig config = JawReadingConfig{}, int min_beams = 0)
{
  return SafetyGate(demo_config(), kMinimumClearanceM, 0, {}, min_beams, config);
}

}  // namespace

TEST(JawReadingParity, MatchesTheRuleOnRecordedReadings)
{
  const std::string path = std::string(PRUNING_SIL_CPP_FIXTURE_DIR) + "/jaw_reading_fixture.txt";
  std::ifstream stream(path);
  ASSERT_TRUE(stream.is_open()) << "fixture not found: " << path;
  std::string line;
  ASSERT_TRUE(std::getline(stream, line));
  ASSERT_EQ(line, "pruning_jaw_reading_fixture 1");
  int rows = 0, only_wide = 0, both = 0, neither = 0;
  while (std::getline(stream, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream fields(line);
    double radius_m = 0.0, gap_mm = 0.0;
    int accept_6 = 0, accept_8 = 0, beams = 0;
    ASSERT_TRUE(fields >> radius_m >> gap_mm >> accept_6 >> accept_8 >> beams) << line;
    JawRanges reading;
    reading.gap_m = gap_mm / 1000.0;
    for (int i = 0; i < beams; ++i) {
      double near_mm = 0.0, far_mm = 0.0;
      ASSERT_TRUE(fields >> near_mm >> far_mm) << line;
      reading.near_m.push_back(near_mm / 1000.0);
      reading.far_m.push_back(far_mm / 1000.0);
    }
    ASSERT_TRUE(jaw_ranges_usable(reading)) << line;
    EXPECT_EQ(read_jaw_ranges(reading, radius_m, limit(0.006)).accept, accept_6 == 1) << line;
    EXPECT_EQ(read_jaw_ranges(reading, radius_m, limit(0.008)).accept, accept_8 == 1) << line;
    ++rows;
    only_wide += accept_6 == 0 && accept_8 == 1;
    both += accept_6 == 1 && accept_8 == 1;
    neither += accept_6 == 0 && accept_8 == 0;
  }
  EXPECT_GT(rows, 300);
  EXPECT_GT(only_wide, 0) << "the fixture must exercise the difference between the two limits";
  EXPECT_GT(both, 0);
  EXPECT_GT(neither, 0);
  std::cout << "[parity] " << rows << " recorded jaw readings, " << only_wide
            << " accepted only at 8 mm" << std::endl;
}

TEST(JawReading, BeamKinds)
{
  // The default is 8 mm since December 16, 2026; the 6 mm cases below are pinned.
  EXPECT_DOUBLE_EQ(JawReadingConfig{}.centre_max_m, 0.008);
  const JawReadingConfig narrow = limit(0.006);
  EXPECT_EQ(jaw_beam_kind(-1.0, -1.0, kGap, kRadius, narrow), JawBeamKind::kClear);
  EXPECT_EQ(jaw_beam_kind(0.010, -1.0, kGap, kRadius, narrow), JawBeamKind::kForeign);
  EXPECT_EQ(jaw_beam_kind(0.011, 0.011, kGap, kRadius, narrow), JawBeamKind::kSpur);
  // 7 mm off centre: foreign at 6 mm, a spur at 8 mm.
  EXPECT_EQ(jaw_beam_kind(0.018, 0.004, kGap, kRadius, narrow), JawBeamKind::kForeign);
  EXPECT_EQ(jaw_beam_kind(0.018, 0.004, kGap, kRadius, limit(0.008)), JawBeamKind::kSpur);
  // Thicker than the claimed diameter plus the slack.
  EXPECT_EQ(jaw_beam_kind(0.009, 0.009, kGap, kRadius, narrow), JawBeamKind::kForeign);
  // Exactly on the limit counts as within it.
  const double on_limit = 0.016 + 0.006 - 0.005;
  EXPECT_EQ(
    jaw_beam_kind(on_limit, kGap - on_limit - 0.010, kGap, kRadius, narrow), JawBeamKind::kSpur);
}

TEST(JawReading, NeedsTwoSpurBeamsAndNothingElse)
{
  const JawReadingConfig config;
  const auto spur = read_jaw_ranges(kSpur, kRadius, config);
  EXPECT_TRUE(spur.accept);
  EXPECT_EQ(spur.spur_beams, 2);
  EXPECT_EQ(spur.foreign_beams, 0);
  EXPECT_FALSE(read_jaw_ranges(ranges({0.011, -1.0}, {0.011, -1.0}), kRadius, config).accept);
  const auto wood = read_jaw_ranges(kOtherWood, kRadius, config);
  EXPECT_FALSE(wood.accept);
  EXPECT_EQ(wood.foreign_beams, 1);
}

TEST(JawReading, OnlyACompleteFiniteReadingIsUsable)
{
  EXPECT_FALSE(jaw_ranges_usable(ranges({}, {})));
  EXPECT_FALSE(jaw_ranges_usable(ranges({0.01, 0.01}, {0.01})));
  EXPECT_FALSE(jaw_ranges_usable(ranges({0.01}, {0.01}, 0.0)));
  EXPECT_FALSE(jaw_ranges_usable(ranges({0.01}, {0.01}, kNan)));
  EXPECT_FALSE(jaw_ranges_usable(ranges({kNan}, {0.01})));
  EXPECT_TRUE(jaw_ranges_usable(ranges({-1.0}, {-1.0})));
}

TEST(JawReading, BadLimitsAreRefused)
{
  JawReadingConfig config;
  config.centre_max_m = 0.0;
  EXPECT_THROW(config.validate(), std::invalid_argument);
  config = JawReadingConfig{};
  config.thickness_slack_m = -0.001;
  EXPECT_THROW(config.validate(), std::invalid_argument);
  config = JawReadingConfig{};
  config.min_spur_beams = 0;
  EXPECT_THROW(ranged_gate(config), std::invalid_argument);
}

TEST(SafetyGateJawReading, IsOffByDefaultAndThenChangesNothing)
{
  for (const auto & jaw : {std::optional<JawRanges>{}, std::optional<JawRanges>{kEmpty},
      std::optional<JawRanges>{kOtherWood}})
  {
    SafetyGate gate(demo_config());
    auto inputs = clear_inputs(jaw);
    inputs.prior_cut_phase = "closing";
    const auto verdict = gate.step(inputs);
    EXPECT_TRUE(verdict.passed && verdict.closure_authorized);
    EXPECT_FALSE(verdict.jaw_reading_ok.has_value());
  }
  EXPECT_FALSE(SafetyGate(demo_config()).jaw_reading().has_value());
}

TEST(SafetyGateJawReading, ClosureNeedsOneCentredSpurAndNothingElse)
{
  for (const auto & jaw : {kEmpty, kOtherWood}) {
    auto gate = ranged_gate();
    const auto verdict = gate.step(clear_inputs(jaw));
    EXPECT_TRUE(verdict.passed);
    EXPECT_FALSE(verdict.closure_authorized);
    ASSERT_TRUE(verdict.jaw_reading_ok.has_value());
    EXPECT_FALSE(*verdict.jaw_reading_ok);
  }
  auto gate = ranged_gate();
  const auto verdict = gate.step(clear_inputs(kSpur));
  EXPECT_TRUE(verdict.passed && verdict.closure_authorized && *verdict.jaw_reading_ok);
}

TEST(SafetyGateJawReading, ClosingOnOtherWoodStopsAndLatches)
{
  auto gate = ranged_gate();
  auto inputs = clear_inputs(kSpur);
  inputs.prior_cut_phase = "closing";
  EXPECT_TRUE(gate.step(inputs).passed);
  inputs.jaw_ranges = kOtherWood;
  auto verdict = gate.step(inputs);
  EXPECT_FALSE(verdict.passed);
  EXPECT_EQ(verdict.reason, "jaw_reading_refused_during_closure");
  inputs.jaw_ranges = kSpur;
  verdict = gate.step(inputs);
  EXPECT_FALSE(verdict.passed) << "a hold must latch";
  EXPECT_EQ(verdict.latched_reason, "jaw_reading_refused_during_closure");
}

TEST(SafetyGateJawReading, AMissingOrUnusableReadingHolds)
{
  for (const auto & jaw : {std::optional<JawRanges>{},
      std::optional<JawRanges>{ranges({kNan, 0.011}, {0.011, 0.011})}})
  {
    auto gate = ranged_gate();
    const auto verdict = gate.step(clear_inputs(jaw));
    EXPECT_FALSE(verdict.passed);
    EXPECT_EQ(verdict.reason, "jaw_reading_missing");
  }
}

TEST(SafetyGateJawReading, KeepsTheExistingPrecedence)
{
  {
    auto gate = ranged_gate();
    auto inputs = clear_inputs();
    inputs.observation.vision_valid = false;
    EXPECT_EQ(gate.step(inputs).reason, "vision_invalid");
  }
  {
    auto gate = ranged_gate();
    auto inputs = clear_inputs(kOtherWood);
    inputs.prior_cut_phase = "closing";
    inputs.observation.mouth_position_w = {0.27, 0.63, 0.81};
    EXPECT_EQ(gate.step(inputs).reason, "gate_lost_during_closure");
  }
  {
    auto gate = ranged_gate();
    auto inputs = clear_inputs();
    inputs.prior_cut_phase = "released";
    inputs.prior_detached = true;
    const auto verdict = gate.step(inputs);
    EXPECT_TRUE(verdict.passed && verdict.closure_authorized);
  }
}

TEST(SafetyGateJawReading, WithBothJawChannelsOnBothMustAgree)
{
  {
    auto gate = ranged_gate(JawReadingConfig{}, 1);
    auto inputs = clear_inputs(kSpur);
    inputs.jaw_beams_blocked = 2;
    EXPECT_TRUE(gate.step(inputs).closure_authorized);
  }
  {
    auto gate = ranged_gate(JawReadingConfig{}, 1);
    auto inputs = clear_inputs(kOtherWood);
    inputs.jaw_beams_blocked = 3;
    EXPECT_FALSE(gate.step(inputs).closure_authorized);
  }
  {
    auto gate = ranged_gate(JawReadingConfig{}, 1);
    auto inputs = clear_inputs(kSpur);
    inputs.prior_cut_phase = "closing";
    inputs.jaw_beams_blocked = 0;
    EXPECT_EQ(gate.step(inputs).reason, "jaw_empty_during_closure");
  }
}

TEST(SafetyGateJawReading, TheWiderLimitKeepsASpurSevenMillimetresOffCentre)
{
  const auto off_centre = ranges({0.018, 0.018}, {0.004, 0.004});
  auto narrow = ranged_gate(limit(0.006));
  EXPECT_FALSE(narrow.step(clear_inputs(off_centre)).closure_authorized);
  auto wide = ranged_gate();
  EXPECT_TRUE(wide.step(clear_inputs(off_centre)).closure_authorized);
}
