// A small C interface, so that tools/tracker_parity.py can give the same arrays to both trackers.
#include <chrono>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "pruning_tracker_cpp/config_by_name.hpp"
#include "pruning_tracker_cpp/point_tracker.hpp"

using pruning_tracker_cpp::Frame;
using pruning_tracker_cpp::Measurement;
using pruning_tracker_cpp::PointTracker;
using pruning_tracker_cpp::TrackerConfig;

extern "C" {

struct PtMeasurement
{
  char state[48];
  char reason[64];
  char detail[64];
  double target_world_m[3];
  double pixel[2];
  double confidence;
  double patch_correlation;
  double milliseconds;
  int feature_count;
  int has_target;
  int requires_reinitialize;
};

void * pt_create(const char * const * names, const double * values, int count, char * error, int size)
{
  try {
    TrackerConfig config;
    for (int i = 0; i < count; ++i) {pruning_tracker_cpp::set_by_name(config, names[i], values[i]);}
    return new PointTracker(config);
  } catch (const std::exception & problem) {
    std::strncpy(error, problem.what(), static_cast<std::size_t>(size) - 1);
    return nullptr;
  }
}

void pt_destroy(void * tracker) {delete static_cast<PointTracker *>(tracker);}

static void fill(PtMeasurement * out, const Measurement & seen, double milliseconds)
{
  std::memset(out, 0, sizeof(*out));
  std::strncpy(out->state, seen.state.c_str(), sizeof(out->state) - 1);
  std::strncpy(out->reason, seen.reason.c_str(), sizeof(out->reason) - 1);
  std::strncpy(out->detail, seen.detail.c_str(), sizeof(out->detail) - 1);
  out->has_target = seen.target_world_m ? 1 : 0;
  for (int i = 0; i < 3 && seen.target_world_m; ++i) {out->target_world_m[i] = (*seen.target_world_m)[i];}
  out->pixel[0] = seen.pixel.x;
  out->pixel[1] = seen.pixel.y;
  out->confidence = seen.confidence;
  out->patch_correlation = seen.patch_correlation;
  out->milliseconds = milliseconds;
  out->feature_count = seen.feature_count;
  out->requires_reinitialize = seen.requires_reinitialize ? 1 : 0;
}

static cv::Mat view(const void * data, int rows, int cols, int type)
{
  // OpenCV has no read-only matrix; nothing here writes to these.
  return data == nullptr ? cv::Mat() : cv::Mat(rows, cols, type, const_cast<void *>(data));
}

/// Returns 0, or 1 if the inputs were refused. ``depth`` and ``mask`` may be null.
int pt_initialize(
  void * tracker, const unsigned char * rgb, const float * depth, const unsigned char * mask, int rows,
  int cols, float u, float v, PtMeasurement * out)
{
  try {
    fill(
      out, static_cast<PointTracker *>(tracker)->initialize(
        view(rgb, rows, cols, CV_8UC3), {u, v}, view(depth, rows, cols, CV_32FC1),
        view(mask, rows, cols, CV_8UC1)), 0.0);
    return 0;
  } catch (const std::exception &) {
    return 1;
  }
}

/// ``camera_matrix`` is 3 x 3 and ``world_from_optical`` 4 x 4, both by rows.
int pt_update(
  void * tracker, const unsigned char * rgb, const float * depth, const unsigned char * mask, int rows,
  int cols, const double * camera_matrix, const double * world_from_optical, PtMeasurement * out)
{
  try {
    const Frame frame{
      view(rgb, rows, cols, CV_8UC3), view(depth, rows, cols, CV_32FC1), cv::Matx33d(camera_matrix),
      cv::Matx44d(world_from_optical), view(mask, rows, cols, CV_8UC1)};
    const auto start = std::chrono::steady_clock::now();
    const Measurement seen = static_cast<PointTracker *>(tracker)->update(frame);
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
    fill(out, seen, took.count());
    return 0;
  } catch (const std::exception &) {
    return 1;
  }
}

}  // extern "C"
