// The two stop-or-go checks of the pruning demo, and the rules that combine them.
//
// Ports of:
//   sensor_guard         isaaclab_pruning.task.safety_gate.sensor_guard
//   evaluate_cut_gate    isaaclab_pruning.task.simulated_cut.evaluate_cut_gate
//   tool_mouth_geometry  isaaclab_pruning.task.simulated_cut.tool_mouth_geometry
//   SafetyGate           isaaclab_pruning.task.safety_gate.SafetyGateReference
//   read_jaw_ranges      isaaclab_pruning.task.jaw_reading.read
//
// The port is checked against the Python on recorded Isaac cycles
// (test/test_safety_gates.cpp and tools/validate_safety_gate.py), not against itself.
// No ROS here: safety_gate_node.cpp wraps this in a node. Geometry limits are the
// demo's (demo_cut_config), not hardware ratings.

#ifndef PRUNING_SIL_CPP__SAFETY_GATES_HPP_
#define PRUNING_SIL_CPP__SAFETY_GATES_HPP_

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace pruning_sil_cpp
{

using Vec3 = std::array<double, 3>;

inline constexpr double kMinimumClearanceM = 0.06;
inline constexpr int kMissingFramesLimit = 4;
/// The per-sensor ToF rule's limit for a gate built without one, and the node parameter's
/// default. 0 switches the rule off and has to be stated. The Python reference has the same
/// constant (TOF_SENSOR_MISSING_FRAMES_DEFAULT).
inline constexpr int kTofSensorMissingFramesDefault = 4;
inline constexpr double kHazardContactForceN = 5.0;

inline const char * const kOperatorHold = "operator_hold";
/// One sensor had no usable zone for the configured number of consecutive cycles.
inline const char * const kTofLeftMissing = "tof_left_missing";
inline const char * const kTofRightMissing = "tof_right_missing";
inline const char * const kGateLostDuringClosure = "gate_lost_during_closure";
/// The jaw-presence channel is required and this cycle has no usable reading.
inline const char * const kJawPresenceMissing = "jaw_presence_missing";
/// The cutter is closing and fewer beams than required are blocked.
inline const char * const kJawEmptyDuringClosure = "jaw_empty_during_closure";
/// The jaw-reading channel is required and this cycle has no usable ranges.
inline const char * const kJawReadingMissing = "jaw_reading_missing";
/// The cutter is closing and the ranges do not show one centred spur and nothing else.
inline const char * const kJawReadingRefusedDuringClosure = "jaw_reading_refused_during_closure";

/// Limits of the ranged jaw reading (isaaclab_pruning.task.jaw_reading.JawReadingConfig).
/// Demo limits, not hardware ratings. 8 mm is the centre limit since December 16, 2026.
struct JawReadingConfig
{
  /// An obstruction's centre may be this far from the middle of the gap.
  double centre_max_m{0.008};
  /// An obstruction may be this much thicker than the claimed spur's diameter.
  double thickness_slack_m{0.002};
  /// Spur-like beams needed to accept.
  int min_spur_beams{2};

  void validate() const;
};

/// One ranged reading of the beam grid across the jaw gap. Beam i's first obstruction is
/// near_m[i] from the first jaw face and far_m[i] from the second; negative when that side
/// sees none. gap_m is the distance between the faces.
struct JawRanges
{
  double gap_m{0.0};
  std::vector<double> near_m;
  std::vector<double> far_m;
};

enum class JawBeamKind {kClear, kSpur, kForeign};

struct JawReadingResult
{
  bool accept{false};
  int spur_beams{0};
  int foreign_beams{0};
};

/// Whether the rule can be applied: a finite positive gap and one finite pair per beam.
bool jaw_ranges_usable(const JawRanges & ranges);
JawBeamKind jaw_beam_kind(
  double near_m, double far_m, double gap_m, double radius_m, const JawReadingConfig & config);
/// One centred spur of the claimed radius, and nothing else between the jaws.
/// Call only on usable ranges.
JawReadingResult read_jaw_ranges(
  const JawRanges & ranges, double radius_m, const JawReadingConfig & config);

/// Result of one time-of-flight check. `reason` is empty when the check passes.
struct SensorGuardResult
{
  std::string reason;
  int consecutive_missing{0};
  std::size_t usable_zones{0};
  double min_range_m{std::numeric_limits<double>::quiet_NaN()};
  /// Index of the nearest usable zone in the pooled ranges; npos when none.
  std::size_t min_index{static_cast<std::size_t>(-1)};
};

/// A zone counts only if flagged valid, finite and positive. Both sensors are pooled.
SensorGuardResult sensor_guard(
  const std::vector<double> & ranges,
  const std::vector<bool> & valid,
  int consecutive_missing,
  double minimum_clearance_m = kMinimumClearanceM);

/// Cut-gate limits. Defaults are demo_cut_config's, which the recorded runs used.
struct CutConfig
{
  std::string selected_target_id;
  double max_branch_radius_m{0.012};
  double mouth_position_tolerance_m{0.008};
  double alignment_tolerance_deg{15.0};
  double vision_max_age_s{0.25};
  std::vector<std::string> allowed_semantics{"branch", "spur"};

  /// Throws std::invalid_argument on the same inputs CutConfig.__post_init__ rejects.
  void validate() const;
};

struct CutObservation
{
  double time_s{0.0};
  double vision_timestamp_s{0.0};
  std::string target_id;
  std::string target_semantic;
  bool vision_valid{false};
  Vec3 target_position_w{};
  Vec3 target_axis_w{};
  double target_radius_m{0.0};
  Vec3 mouth_position_w{};
  Vec3 cutter_closing_axis_w{};
  bool hazard_contact{false};
  std::string vision_source{"live"};
  std::optional<double> held_target_timestamp_s;
};

struct CutCertificate
{
  bool safe_to_approach{false};
  bool ready_to_close{false};
  std::vector<std::string> reasons;
  std::optional<double> mouth_distance_m;
  std::optional<double> perpendicularity_error_deg;
  std::optional<double> vision_age_s;
  std::string vision_source{"live"};
  std::optional<double> held_target_age_s;
  std::vector<std::string> waived_checks;
};

/// Result of the per-sensor missing-frames rule. `reason` is empty when neither sensor
/// has reached the limit.
struct SensorMissingResult
{
  std::string reason;
  /// Consecutive cycles without a usable zone: left, right.
  std::array<int, 2> consecutive_missing{{0, 0}};
};

/// The missing-frames rule for each sensor on its own. `ranges` and `valid` hold the left
/// sensor's zones and then the right's, in equal halves. A zone counts as in sensor_guard.
/// The left sensor is named first when both reach the limit in the same cycle.
/// Throws std::invalid_argument when the zones cannot be split in two.
SensorMissingResult sensor_missing_guard(
  const std::vector<double> & ranges,
  const std::vector<bool> & valid,
  const std::array<int, 2> & consecutive_missing,
  int limit);

/// Fails closed on identity, age, contact, radius, or malformed geometry.
CutCertificate evaluate_cut_gate(const CutObservation & observation, const CutConfig & config);

/// The jaw mouth position and closing axis in the pose's frame. Pose is x y z w qx qy qz.
/// Throws std::invalid_argument on a nonfinite pose, zero quaternion or zero axis.
std::pair<Vec3, Vec3> tool_mouth_geometry(
  const std::array<double, 7> & tool_pose_wxyz,
  const Vec3 & mouth_offset_tool,
  const Vec3 & closing_axis_tool);

/// Everything the gate sees in one control cycle.
struct GateInputs
{
  std::vector<double> tof_ranges;
  std::vector<bool> tof_valid;
  CutObservation observation;
  /// Cutter state before this cycle's observation, from the controller's previous report.
  std::string prior_cut_phase{"approach"};
  bool prior_detached{false};
  bool operator_hold{false};
  /// Blocked beams of the jaw-gap grid this cycle; empty when there is no reading.
  std::optional<int> jaw_beams_blocked;
  /// Each beam's range from both jaw faces this cycle; empty when there is no reading.
  std::optional<JawRanges> jaw_ranges;
};

struct GateVerdict
{
  bool passed{false};
  std::string reason;
  std::string latched_reason;
  SensorGuardResult tof;
  CutCertificate certificate;
  bool closure_authorized{false};
  /// Empty when the jaw-presence channel is off; otherwise whether enough beams were blocked.
  std::optional<bool> jaw_presence_ok;
  /// Empty when the jaw-reading channel is off; otherwise whether the ranges show one
  /// centred spur and nothing else.
  std::optional<bool> jaw_reading_ok;
  /// Empty when the per-sensor ToF rule is off; otherwise each sensor's consecutive
  /// cycles without a usable zone (left, right).
  std::optional<std::array<int, 2>> tof_sensor_missing_frames;
};

/// Combines the two checks as the Isaac recorder and SimulatedCutController do, and
/// latches the first hold. Precedence: operator, then ToF, then the cut check.
///
/// Jaw presence is optional and off at `jaw_presence_min_beams` 0. With it on, closure
/// is authorized only while at least that many beams of the jaw-gap grid are blocked,
/// and a closure that continues with fewer stops. It is an input the controller does
/// not produce. With it off, every verdict is what it was before the rule existed.
///
/// The ranged jaw reading is optional and off when `jaw_reading` is empty. With it on,
/// closure is authorized only while the ranges show one centred spur of the target's
/// claimed radius and nothing else between the jaws, and a closure that continues without
/// that stops. The two jaw channels are independent; with both on, both must agree.
///
/// The per-sensor ToF rule is on by default at `kTofSensorMissingFramesDefault` cycles and
/// off at `tof_sensor_missing_frames` 0. The pooled check cannot see one sensor that
/// reports nothing while the other still sees something. With the rule on, either sensor
/// going that many consecutive cycles without a usable zone stops the arm. It adds a stop
/// and removes none.
/// What is known of a control cycle some of whose messages have not come.
struct HoleView
{
  /// A later cycle has all its messages. Every topic keeps its order, so what is missing here is lost.
  bool newer_whole{false};
  /// A message came that cannot be used. That is worse than one that did not come.
  bool malformed{false};
  /// The largest contact force, if that message came.
  std::optional<double> contact_n;
  /// Every range that came; NaN where a zone has no reading.
  std::vector<double> ranges;
};

/// Whether the gate waits for a cycle with a hole, holds because of what did come, or passes over it.
/// Off it always waits. On, never two in a row. A cycle passed over gives the arm and the jaw no command:
/// the arm ends the step it is in, and the jaw stays where it is.
class HoleRule
{
public:
  enum class Answer {kWait, kPassOver, kHold};
  struct Verdict
  {
    Answer answer{Answer::kWait};
    std::string reason;
  };

  explicit HoleRule(
    bool on = false, double minimum_clearance_m = kMinimumClearanceM,
    double hazard_force_n = kHazardContactForceN)
  : on_(on), minimum_clearance_m_(minimum_clearance_m), hazard_force_n_(hazard_force_n) {}

  Verdict judge(const HoleView & view) const;
  void passed_over() {last_was_passed_over_ = true;}
  void decided() {last_was_passed_over_ = false;}

private:
  bool on_;
  double minimum_clearance_m_;
  double hazard_force_n_;
  bool last_was_passed_over_{false};
};

class SafetyGate
{
public:
  explicit SafetyGate(
    CutConfig config,
    double minimum_clearance_m = kMinimumClearanceM,
    int initial_missing = 0,
    std::string initial_latched_reason = {},
    int jaw_presence_min_beams = 0,
    std::optional<JawReadingConfig> jaw_reading = std::nullopt,
    int tof_sensor_missing_frames = kTofSensorMissingFramesDefault);

  GateVerdict step(const GateInputs & inputs);

  /// Latch a hold the checks did not produce (an input fault, an operator request).
  void latch(const std::string & reason);

  const std::string & latched_reason() const {return latched_reason_;}
  bool latched() const {return !latched_reason_.empty();}
  int consecutive_missing() const {return missing_;}
  int jaw_presence_min_beams() const {return jaw_presence_min_beams_;}
  const std::optional<JawReadingConfig> & jaw_reading() const {return jaw_reading_;}
  int tof_sensor_missing_frames() const {return tof_sensor_missing_frames_;}
  const CutConfig & config() const {return config_;}

private:
  CutConfig config_;
  double minimum_clearance_m_;
  int missing_;
  std::string latched_reason_;
  int jaw_presence_min_beams_;
  std::optional<JawReadingConfig> jaw_reading_;
  int tof_sensor_missing_frames_;
  std::array<int, 2> sensor_missing_{{0, 0}};
};

}  // namespace pruning_sil_cpp

#endif  // PRUNING_SIL_CPP__SAFETY_GATES_HPP_
