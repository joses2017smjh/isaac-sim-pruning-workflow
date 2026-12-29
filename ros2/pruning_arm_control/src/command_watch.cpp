#include "pruning_arm_control/command_watch.hpp"

#include <cmath>
#include <stdexcept>

namespace pruning_arm_control
{

bool usable(const Pose & pose)
{
  for (const double value : pose) {
    if (!std::isfinite(value)) {return false;}
  }
  const double length = std::sqrt(
    pose[3] * pose[3] + pose[4] * pose[4] + pose[5] * pose[5] + pose[6] * pose[6]);
  return std::abs(length - 1.0) <= 1e-3;
}

CommandWatch::CommandWatch(const Limits & limits)
: limits_(limits)
{
  if (limits.deadline_ns <= 0 || limits.max_age_ns <= 0) {
    throw std::invalid_argument("the deadline and the oldest age must be positive");
  }
}

bool CommandWatch::start(const Target & measured, std::int64_t now_ns)
{
  started_ns_ = now_ns;
  obeyed_ns_ = seen_ns_ = accepted_at_ns_ = 0;
  if (!usable(measured.pose) || !std::isfinite(measured.jaw)) {
    state_ = State::kHeld;
    reason_ = Reason::kUnusableArm;
    return false;
  }
  out_ = measured;
  state_ = State::kWaiting;
  reason_ = Reason::kNone;
  return true;
}

void CommandWatch::hold(const Target & measured, Reason reason)
{
  // Where the arm is, not where it was sent. Without a usable measurement the last target is the best that is known.
  if (usable(measured.pose) && std::isfinite(measured.jaw)) {out_ = measured;}
  state_ = State::kHeld;
  reason_ = reason;
}

const Target & CommandWatch::update(
  const Target & measured, const std::optional<Command> & newest, std::int64_t now_ns, bool stop)
{
  if (state_ == State::kHeld) {return out_;}
  if (!usable(measured.pose) || !std::isfinite(measured.jaw)) {
    hold(measured, Reason::kUnusableArm);
    return out_;
  }
  if (stop) {
    hold(measured, Reason::kStopAsked);
    return out_;
  }
  if (newest && newest->stamp_ns != seen_ns_) {
    seen_ns_ = newest->stamp_ns;
    const Target & target = newest->target;
    if (newest->stamp_ns < started_ns_) {
      // Left over from before the start: it answers a measurement of another run. Not obeyed, and no fault.
    } else if (newest->stamp_ns < obeyed_ns_) {
      hold(measured, Reason::kBackInTime);
      return out_;
    } else if (!newest->frame_ok || !usable(target.pose) || !(target.jaw >= 0.0 && target.jaw <= 1.0)) {
      hold(measured, Reason::kUnusableCommand);
      return out_;
    } else if (now_ns - newest->stamp_ns <= limits_.max_age_ns) {
      out_ = target;
      state_ = State::kFollowing;
      obeyed_ns_ = newest->stamp_ns;
      accepted_at_ns_ = now_ns;
    }
  }
  if (state_ == State::kFollowing && now_ns - accepted_at_ns_ > limits_.deadline_ns) {
    hold(measured, Reason::kNoCommand);
  }
  return out_;
}

}  // namespace pruning_arm_control
