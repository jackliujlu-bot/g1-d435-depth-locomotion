#pragma once

#include <cmath>
#include <cstddef>
#include <string>

namespace startup {

enum class NativeAction { RequestDamping, ReleaseMode, AlreadyReleased, Reject };

inline NativeAction native_action(const std::string& service, int fsm_result, int fsm,
                                  float max_kp, float max_tau,
                                  std::size_t user_packets) {
  if (user_packets != 0 || !std::isfinite(max_kp) || !std::isfinite(max_tau))
    return NativeAction::Reject;
  if (service.empty()) return NativeAction::AlreadyReleased;
  if (fsm_result != 0) return NativeAction::Reject;
  if (service != "ai") return NativeAction::Reject;
  if (fsm != 1 || max_kp > .001f || max_tau > .1f)
    return NativeAction::RequestDamping;
  return NativeAction::ReleaseMode;
}

inline bool remote_enabled(bool debug_owned, bool command_channels_quiet,
                           std::size_t raw_damping_frames) {
  return debug_owned && command_channels_quiet && raw_damping_frames > 0;
}

}  // namespace startup
