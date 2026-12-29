// Every rule of the arm's side on its own. Times are in milliseconds, one update every 10 ms.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

#include "pruning_arm_control/command_watch.hpp"

using pruning_arm_control::Command;
using pruning_arm_control::CommandWatch;
using pruning_arm_control::Limits;
using pruning_arm_control::Reason;
using pruning_arm_control::State;
using pruning_arm_control::Target;

namespace
{
constexpr std::int64_t kMs = 1'000'000;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

Target at(double x, double jaw = 0.0)
{
  Target out;
  out.pose[0] = x;
  out.jaw = jaw;
  return out;
}

Command command(std::int64_t stamp_ms, double x, double jaw = 0.0)
{
  return Command{stamp_ms * kMs, at(x, jaw), true};
}

struct Arm
{
  CommandWatch watch{Limits{250 * kMs, 350 * kMs}};
  explicit Arm(std::int64_t start_ms = 1000) {EXPECT_TRUE(watch.start(at(0.0), start_ms * kMs));}
  Target step(std::int64_t now_ms, const std::optional<Command> & newest, const Target & measured)
  {
    return watch.update(measured, newest, now_ms * kMs);
  }
};
}  // namespace

TEST(CommandWatch, StaysWhereItStartedUntilTheFirstCommand)
{
  Arm arm;
  for (int ms = 1010; ms < 5000; ms += 10) {
    EXPECT_EQ(arm.step(ms, std::nullopt, at(0.001)).pose[0], 0.0);  // the start's pose, though the arm has sagged
  }
  EXPECT_EQ(arm.watch.state(), State::kWaiting);
  EXPECT_EQ(arm.step(5000, command(4990, 0.1), at(0.0)).pose[0], 0.1);
  EXPECT_EQ(arm.watch.state(), State::kFollowing);
}

TEST(CommandWatch, ACommandFromBeforeTheStartIsNotObeyed)
{
  Arm arm;
  EXPECT_EQ(arm.step(1010, command(990, 0.1), at(0.0)).pose[0], 0.0);
  EXPECT_EQ(arm.watch.state(), State::kWaiting);
  EXPECT_EQ(arm.watch.reason(), Reason::kNone);
}

TEST(CommandWatch, HoldsWhereTheArmIsOnceTheDeadlineHasPassed)
{
  Arm arm;
  const auto last = command(1100, 0.1, 0.5);
  arm.step(1110, last, at(0.0));
  EXPECT_EQ(arm.step(1360, last, at(0.05, 0.4)).pose[0], 0.1);  // 250 ms: not yet over
  const Target held = arm.step(1370, last, at(0.06, 0.4));
  EXPECT_EQ(held.pose[0], 0.06);
  EXPECT_EQ(held.jaw, 0.4);
  EXPECT_EQ(arm.watch.state(), State::kHeld);
  EXPECT_EQ(arm.watch.reason(), Reason::kNoCommand);
}

TEST(CommandWatch, NothingThatArrivesLaterEndsAHold)
{
  Arm arm;
  arm.step(1110, command(1100, 0.1), at(0.0));
  arm.step(1370, command(1100, 0.1), at(0.06));
  for (int ms = 1380; ms < 3000; ms += 100) {
    EXPECT_EQ(arm.step(ms, command(ms - 5, 0.2, 1.0), at(0.07)).pose[0], 0.06);
  }
  EXPECT_EQ(arm.watch.state(), State::kHeld);
  EXPECT_TRUE(arm.watch.start(at(0.07), 3000 * kMs));  // only a new start does
  EXPECT_EQ(arm.step(3010, command(3005, 0.2), at(0.07)).pose[0], 0.2);
}

TEST(CommandWatch, AnOldCommandDoesNotCountAsOne)
{
  Arm arm;
  arm.step(1350, command(1010, 0.1), at(0.0));  // 340 ms old: obeyed
  EXPECT_EQ(arm.step(1400, command(1020, 0.2), at(0.05)).pose[0], 0.1);  // 380 ms old: not obeyed
  arm.step(1600, command(1020, 0.2), at(0.05));
  EXPECT_EQ(arm.watch.state(), State::kFollowing);
  arm.step(1610, command(1020, 0.2), at(0.05));  // the deadline still runs from the first
  EXPECT_EQ(arm.watch.reason(), Reason::kNoCommand);
  Arm fresh;
  EXPECT_EQ(fresh.step(1470, command(1110, 0.2), at(0.0)).pose[0], 0.0);  // 360 ms old, nothing obeyed before
  EXPECT_EQ(fresh.step(1480, command(1130, 0.2), at(0.0)).pose[0], 0.2);  // 350 ms old
}

TEST(CommandWatch, ACommandThatGoesBackInTimeHolds)
{
  Arm arm;
  arm.step(1210, command(1200, 0.1), at(0.0));
  arm.step(1220, command(1100, 0.2), at(0.01));
  EXPECT_EQ(arm.watch.reason(), Reason::kBackInTime);
}

TEST(CommandWatch, AnUnusableCommandHolds)
{
  const auto reason = [](const Command & bad) {
      Arm arm;
      arm.step(1110, command(1100, 0.1), at(0.0));
      const Target out = arm.step(1210, bad, at(0.02));
      EXPECT_EQ(out.pose[0], 0.02);
      return arm.watch.reason();
    };
  EXPECT_EQ(reason(command(1200, kNan)), Reason::kUnusableCommand);
  EXPECT_EQ(reason(command(1200, 0.1, kNan)), Reason::kUnusableCommand);
  EXPECT_EQ(reason(command(1200, 0.1, 1.01)), Reason::kUnusableCommand);
  EXPECT_EQ(reason(command(1200, 0.1, -0.01)), Reason::kUnusableCommand);
  Command turned = command(1200, 0.1);
  turned.target.pose[3] = 0.5;
  EXPECT_EQ(reason(turned), Reason::kUnusableCommand);
  Command elsewhere = command(1200, 0.1);
  elsewhere.frame_ok = false;
  EXPECT_EQ(reason(elsewhere), Reason::kUnusableCommand);
}

TEST(CommandWatch, AnArmThatCannotSayWhereItIsIsHeldAtTheLastTarget)
{
  Arm arm;
  arm.step(1110, command(1100, 0.1), at(0.0));
  EXPECT_EQ(arm.step(1120, command(1100, 0.1), at(kNan)).pose[0], 0.1);
  EXPECT_EQ(arm.watch.reason(), Reason::kUnusableArm);
  CommandWatch watch{Limits{}};
  EXPECT_FALSE(watch.start(at(kNan), 0));
  EXPECT_EQ(watch.state(), State::kHeld);
}

TEST(CommandWatch, IsHeldBeforeAnyStartAndRefusesLimitsOfZero)
{
  CommandWatch watch{Limits{}};
  watch.update(at(0.3), command(10, 0.1), 20 * kMs);
  EXPECT_EQ(watch.state(), State::kHeld);
  EXPECT_THROW(CommandWatch(Limits{0, 1}), std::invalid_argument);
  EXPECT_THROW(CommandWatch(Limits{1, 0}), std::invalid_argument);
}

TEST(CommandWatch, AskedToStopItStopsWhereTheArmIsAndNotWhereACommandSays)
{
  Arm arm;
  arm.step(1110, command(1100, 0.1), at(0.0));
  // A new command comes in the same update, for a place the arm has already left.
  const Target held = arm.watch.update(at(0.06, 0.4), command(1200, 0.02), 1210 * kMs, true);
  EXPECT_EQ(held.pose[0], 0.06);
  EXPECT_EQ(held.jaw, 0.4);
  EXPECT_EQ(arm.watch.reason(), Reason::kStopAsked);
  // Nobody asks any more, and commands go on. It stays held.
  EXPECT_EQ(arm.step(1310, command(1300, 0.1), at(0.06)).pose[0], 0.06);
  EXPECT_EQ(arm.watch.state(), State::kHeld);
}

TEST(CommandWatch, AStopBeforeTheFirstCommandCounts)
{
  Arm arm;
  arm.watch.update(at(0.0), std::nullopt, 1010 * kMs, true);
  EXPECT_EQ(arm.step(1110, command(1100, 0.1), at(0.0)).pose[0], 0.0);
  EXPECT_EQ(arm.watch.state(), State::kHeld);
}
