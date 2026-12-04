#pragma once
#include "contract.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace standfix {
// Exact FixStand gains from Unitree's deployment configuration; policy gains
// remain unchanged and are used only after the policy handover completes.
constexpr std::array<double,29> kp={100,100,100,150,40,40,100,100,100,150,40,40,
  200,200,200,40,40,40,40,40,40,40,40,40,40,40,40,40,40};
constexpr std::array<double,29> kd={2,2,2,4,2,2,2,2,2,4,2,2,5,5,5,
  10,10,10,10,10,10,10,10,10,10,10,10,10,10};
constexpr double prepare_s=2.;
constexpr double warmup_s=2.;
constexpr double handover_s=3.;
inline double blend(double elapsed,double duration) {
  if(!std::isfinite(elapsed) || duration<=0)throw std::runtime_error("Invalid blend time");
  const double u=std::clamp(elapsed/duration,0.,1.);return u*u*(3-2*u);
}
// Ramp joystick commands smoothly from zero when motion is first requested.
struct PolicyMix {
  double alpha=0,from=0,started=0;bool moving=false;
  void reset(double t){alpha=from=0;started=t;moving=false;}
  double update(double t,bool request_motion){
    if(request_motion!=moving){from=alpha;started=t;moving=request_motion;}
    const double goal=moving?1.:0.;
    alpha=from+(goal-from)*blend(t-started,handover_s);return alpha;
  }
};
inline bool motion_requested(const std::array<float,3>& command){
  return command[0]!=0 || command[1]!=0 || command[2]!=0;
}
inline std::array<float,3> commissioned_command(const std::array<float,3>& command,bool idle_only){
  return idle_only?std::array<float,3>{}:command;
}
inline bool refresh_held_depth(size_t step,bool initialized,double held_age_s){
  return step%2==0 || !initialized || held_age_s>.06;
}
inline bool unexpected_idle_speed(double speed,double command_norm,double since_motion_request_s){
  // Moving joints are expected while the policy is finishing a step and the
  // 3-second handover is returning to balance. Do not disarm R1 during that.
  return speed>6. && command_norm<.1 && since_motion_request_s>handover_s+.5;
}
struct Output {
  std::array<float,29> target{},stiffness{},damping{};
};
inline Output stand(const std::array<float,29>& initial,double elapsed) {
  const double alpha=blend(elapsed,prepare_s);Output out;
  for(int j=0;j<29;j++) {
    out.target[j]=(1-alpha)*initial[j]+alpha*contract::q0[j];
    out.stiffness[j]=kp[j];out.damping[j]=kd[j];
  }return out;
}
inline Output handover(const std::array<float,29>& anchor,
    const std::array<float,29>& policy_target,double elapsed,double duration=handover_s) {
  const double alpha=blend(elapsed,duration);Output out;
  for(int j=0;j<29;j++) {
    if(!std::isfinite(anchor[j]) || !std::isfinite(policy_target[j]))
      throw std::runtime_error("Nonfinite transition target");
    out.target[j]=(1-alpha)*anchor[j]+alpha*policy_target[j];
    out.stiffness[j]=(1-alpha)*kp[j]+alpha*contract::kp[j];
    out.damping[j]=(1-alpha)*kd[j]+alpha*contract::kd[j];
  }return out;
}
inline std::array<float,29> applied_action(const std::array<float,29>& target) {
  std::array<float,29> action{};
  for(int j=0;j<29;j++)action[j]=(double(target[j])-contract::q0[j])/contract::scale[j];
  return action;
}
}
