// What the arm's own side does with the gate's commands, and without them.
//
// The gate decides whether the arm may move. This decides what happens when the gate is late, silent, gone or not
// yet there. It runs in the arm's control loop, holds no lock, takes no memory, and knows nothing of ROS.
//
//   waiting    No command has been accepted since the start. The arm is told to stay where it was at the start.
//   following  The newest accepted command is passed on.
//   held       The arm is told to stay where it was when this began, and the jaw to stay as it was. Nothing that
//              arrives later ends it; only a new start does.
#ifndef PRUNING_ARM_CONTROL__COMMAND_WATCH_HPP_
#define PRUNING_ARM_CONTROL__COMMAND_WATCH_HPP_

#include <array>
#include <cstdint>
#include <optional>

namespace pruning_arm_control
{

enum class State : std::uint8_t {kWaiting = 0, kFollowing = 1, kHeld = 2};

enum class Reason : std::uint8_t
{
  kNone = 0,
  kNoCommand = 1,        ///< no usable new command within the deadline
  kUnusableCommand = 2,  ///< a value that is not a number, a direction that is none, another frame, a jaw beyond 0..1
  kBackInTime = 3,       ///< older than one already obeyed: a second sender, or a replay
  kUnusableArm = 4,      ///< the arm's own measured pose is not usable
  kStopAsked = 5,        ///< somebody who may stop the arm has asked for it
};

/// x, y, z in metres, then the direction as w, x, y, z.
using Pose = std::array<double, 7>;

struct Target
{
  Pose pose{{0, 0, 0, 1, 0, 0, 0}};
  double jaw{0.0};
};

/// One command of the gate: the pose and the jaw it sent with the same stamp.
struct Command
{
  std::int64_t stamp_ns{0};
  Target target;
  bool frame_ok{false};
};

struct Limits
{
  /// The longest time without a usable new command before the arm is held.
  std::int64_t deadline_ns{250'000'000};
  /// A command that answers a measurement older than this does not count as one.
  std::int64_t max_age_ns{350'000'000};
};

/// Seven numbers, and a direction of length one.
bool usable(const Pose & pose);

class CommandWatch
{
public:
  /// Throws std::invalid_argument unless both limits are positive.
  explicit CommandWatch(const Limits & limits);

  /// Begin at the arm's measured pose. False, and held, if that pose cannot be used.
  bool start(const Target & measured, std::int64_t now_ns);

  /// One control update: where the arm is told to be now. ``newest`` is the last command that arrived, if any; it may
  /// be the same one as in the update before. ``stop`` holds at once, before any command is looked at.
  const Target & update(
    const Target & measured, const std::optional<Command> & newest, std::int64_t now_ns, bool stop = false);

  State state() const {return state_;}
  Reason reason() const {return reason_;}
  /// The stamp of the last command obeyed, 0 before the first.
  std::int64_t obeyed_ns() const {return obeyed_ns_;}

private:
  void hold(const Target & measured, Reason reason);

  Limits limits_;
  State state_{State::kHeld};
  Reason reason_{Reason::kUnusableArm};  // until a start succeeds
  Target out_;
  std::int64_t started_ns_{0}, obeyed_ns_{0}, seen_ns_{0}, accepted_at_ns_{0};
};

}  // namespace pruning_arm_control

#endif  // PRUNING_ARM_CONTROL__COMMAND_WATCH_HPP_
