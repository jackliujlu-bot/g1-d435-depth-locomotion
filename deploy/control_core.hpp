#pragma once
#include "contract.hpp"
#include <unitree/idl/hg/LowCmd_.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace g1_walkrunstop_core {
using Command=unitree_hg::msg::dds_::LowCmd_;
struct Sensors {
  std::array<float,29> q{},dq{};
  std::array<float,4> quaternion{};
  std::array<float,3> gyro{};
};
inline uint32_t crc(const uint32_t* words,size_t n) {
  uint32_t c=0xFFFFFFFFu;
  for(size_t i=0;i<n;i++)for(uint32_t bit=0x80000000u;bit;bit>>=1) {
    const bool high=c&0x80000000u;c<<=1;if(high)c^=0x04c11db7u;
    if(words[i]&bit)c^=0x04c11db7u;
  }
  return c;
}
template<class M> inline uint32_t checksum(const M& msg) {
  static_assert(sizeof(M)%4==0,"Packet word alignment");
  std::array<uint32_t,sizeof(M)/4> words{};
  std::memcpy(words.data(),&msg,sizeof(msg));
  return crc(words.data(),words.size()-1);
}
// Canonical HG packet words: padding bytes are zero on the wire.
inline uint32_t checksum(const Command& msg) {
  std::array<uint32_t,250> words{};size_t n=0;
  words[n++]=uint32_t(msg.mode_pr()) | (uint32_t(msg.mode_machine())<<8);
  auto add_float=[&](float value){std::memcpy(&words[n++],&value,sizeof(value));};
  for(const auto& motor:msg.motor_cmd()) {
    words[n++]=motor.mode();add_float(motor.q());add_float(motor.dq());
    add_float(motor.tau());add_float(motor.kp());add_float(motor.kd());words[n++]=motor.reserve();
  }
  for(auto value:msg.reserve())words[n++]=value;
  if(n!=words.size())throw std::runtime_error("HG command packet layout changed");
  return crc(words.data(),words.size());
}
inline std::array<float,3> gravity(const Sensors& s) {
  double n=0;for(float v:s.quaternion)n+=v*v;n=std::sqrt(n);
  if(!std::isfinite(n)||n<=0)throw std::runtime_error("Invalid quaternion");
  const double w=s.quaternion[0]/n,x=s.quaternion[1]/n,y=s.quaternion[2]/n,z=s.quaternion[3]/n;
  return {float(2*(w*y-x*z)),float(-2*(y*z+w*x)),float(2*(x*x+y*y)-1)};
}
inline std::array<float,96> frame(const Sensors& s,const std::array<float,3>& cmd,
                                const std::array<float,29>& issued) {
  std::array<float,96> result{};const auto g=gravity(s);
  for(int j=0;j<3;j++){result[j]=s.gyro[j];result[3+j]=g[j];result[6+j]=cmd[j];}
  for(int j=0;j<29;j++){result[9+j]=s.q[j]-contract::q0[j];result[38+j]=s.dq[j];result[67+j]=issued[j];}
  for(float v:result)if(!std::isfinite(v))throw std::runtime_error("Invalid observation");
  return result;
}
class History {
  std::array<float,384> values{};bool initialized=false;
 public:
  void reset(){initialized=false;}
  const std::array<float,384>& push(const std::array<float,96>& f) {
    if(!initialized){for(int h=0;h<4;h++)std::copy(f.begin(),f.end(),values.begin()+h*96);initialized=true;}
    else {std::copy(values.begin()+96,values.end(),values.begin());std::copy(f.begin(),f.end(),values.begin()+288);}
    return values;
  }
};
struct Remote {bool valid=false;uint16_t buttons=0;float lx=0,ly=0,rx=0;};
inline Remote remote(const std::array<uint8_t,40>& bytes) {
  Remote r;r.valid=bytes[0]==0x55&&bytes[1]==0x51;
  if(!r.valid)return r;
  r.buttons=uint16_t(bytes[2])|(uint16_t(bytes[3])<<8);
  std::memcpy(&r.lx,bytes.data()+4,4);std::memcpy(&r.rx,bytes.data()+8,4);std::memcpy(&r.ly,bytes.data()+20,4);
  r.valid=std::isfinite(r.lx)&&std::isfinite(r.ly)&&std::isfinite(r.rx)&&
          std::abs(r.lx)<=1.05f&&std::abs(r.ly)<=1.05f&&std::abs(r.rx)<=1.05f;
  return r;
}
inline bool button(const Remote& r,int bit){return r.valid&&(r.buttons&(1u<<bit));}
enum class RemoteIntent { None, Stand, Policy, Passive };
inline RemoteIntent remote_intent(const Remote& r,uint16_t previous_buttons) {
  if(!r.valid)return RemoteIntent::None;
  // Restore the installed Stop V8 bindings. Held R2 overrides every start edge.
  if(button(r,4))return RemoteIntent::Passive;
  const uint16_t rising=r.buttons&~previous_buttons;
  if((rising&(1u<<8))&&(rising&1u))return RemoteIntent::None;
  if(rising&(1u<<8))return RemoteIntent::Stand;
  if(rising&1u)return RemoteIntent::Policy;
  return RemoteIntent::None;
}
inline int requested_mode(int current,RemoteIntent intent) {
  switch(intent){
    case RemoteIntent::Passive:return 0;
    case RemoteIntent::Stand:return 1;
    case RemoteIntent::Policy:return 2;
    default:return current;
  }
}
inline float deadband(float x){x=std::clamp(x,-1.f,1.f);return std::abs(x)<=.08f?0:std::copysign((std::abs(x)-.08f)/.92f,x);}
inline std::array<float,3> velocity(const Remote& r){
  if(!r.valid)return {};
  const float x=deadband(r.ly),y=-deadband(r.lx),yaw=-deadband(r.rx);
  return {x*(x>=0?contract::command_max[0]:-contract::command_min[0]),
          y*(y>=0?contract::command_max[1]:-contract::command_min[1]),
          yaw*(yaw>=0?contract::command_max[2]:-contract::command_min[2])};
}
inline Command damping(const Sensors& s) {
  Command c{};c.mode_machine()=5;c.mode_pr()=0;
  for(int j=0;j<29;j++){auto&m=c.motor_cmd()[j];m.mode()=1;m.q()=s.q[j];m.dq()=m.tau()=m.kp()=0;m.kd()=2;}
  c.crc()=checksum(c);return c;
}
inline void set_pose(Command& c,const std::array<float,29>& target,float gain=1) {
  for(int j=0;j<29;j++) {
    if(!std::isfinite(target[j]))
      throw std::runtime_error("Non-finite joint target at motor "+std::to_string(j));
    auto&m=c.motor_cmd()[j];m.q()=target[j];m.kp()=contract::kp[j]*gain;m.kd()=contract::kd[j];
  }
  c.crc()=checksum(c);
}
inline std::array<float,29> targets(const std::array<float,29>& action,float blend=1) {
  std::array<float,29> target{};
  for(int j=0;j<29;j++) {
    target[j]=contract::q0[j]+contract::scale[j]*action[j]*blend;
    if(!std::isfinite(target[j]))
      throw std::runtime_error("Non-finite policy target at motor "+std::to_string(j));
  }
  return target;
}
}
