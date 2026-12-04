// soup7 深度端到端行走控制器 (G1 29dof + 头部 D435i)。
// 框架沿用本机已验证的 AME1 D435i 部署 (debug/rawcmd 接管、阻尼起步、A/R1/R2、退出恢复 ai), 观测和网络换成 soup7。
//
//   controller --audit|--arm MODEL NETWORK SESSION_DIR [--vx_max V] [--wz_max W] [--cam_pitch_up DEG]
//   --audit: 只读 (不发电机指令): 检查相机/IMU/遥控器, 用实时数据空跑 50 步网络, 保存深度预览后退出
//   --arm  : 接管电机, 进入阻尼等待; A = 2s 到默认姿态 + 2s 零速策略接入; R1 = 摇杆速度策略; R2 或 L1+R1+Select = 立即阻尼
#include "control_core.hpp"
#include "depth_d435.hpp"
#include "policy_soup7.hpp"
#include "stand_transition.hpp"
#include "startup_sequence.hpp"

#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/g1/loco/g1_loco_client.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;
using State = unitree_hg::msg::dds_::LowState_;
using Command = g1_walkrunstop_core::Command;
constexpr double kPi = 3.14159265358979323846;

double now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
volatile std::sig_atomic_t running = 1;
void stop(int) { running = 0; }

struct ProcessLock {  // 与本机其它控制器共用同一把锁, 保证同一时刻只有一个控制器
  int fd = -1;
  ProcessLock() {
    fd = open("/tmp/g1_w5jo_controller.lock", O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB) != 0) throw std::runtime_error("another local controller holds the lock");
  }
  ~ProcessLock() {
    if (fd >= 0) {
      flock(fd, LOCK_UN);
      close(fd);
    }
  }
};

// 遥控器 (与本机 Stop V8/V9 绑定一致)
inline bool emergency_stop(const g1_walkrunstop_core::Remote& r) {
  return r.valid && ((r.buttons & (1u << 4)) || ((r.buttons & 0x0bu) == 0x0bu));
}
enum class Intent { None, Stand, Policy, Passive };
inline Intent soup7_intent(const g1_walkrunstop_core::Remote& r, std::uint16_t previous) {
  if (!r.valid) return Intent::None;
  if (emergency_stop(r)) return Intent::Passive;
  const std::uint16_t rising = r.buttons & ~previous;
  if ((rising & (1u << 8)) && (rising & 1u)) return Intent::None;
  if (rising & (1u << 8)) return Intent::Stand;
  if ((rising & 1u) && !(r.buttons & 0x0au)) return Intent::Policy;
  return Intent::None;
}

struct Receiver {
  State latest;
  Command last_command;
  double stamp = 0;
  std::mutex mutex;
  std::atomic<std::size_t> valid{0}, bad{0}, raw{0}, user{0}, foreign{0};
  std::atomic<bool> stop_seen{false};
  std::deque<std::uint32_t> own_checksums;
  bool own_active = false;
  unitree::robot::ChannelSubscriber<State> state{"rt/lowstate"};
  unitree::robot::ChannelSubscriber<Command> lowcmd{"rt/lowcmd"};
  unitree::robot::ChannelSubscriber<Command> usercmd{"rt/user_lowcmd"};
  Receiver() {
    state.InitChannel(
        [this](const void* data) {
          const auto& message = *static_cast<const State*>(data);
          if (message.crc() != g1_walkrunstop_core::checksum(message)) {
            ++bad;
            return;
          }
          std::lock_guard<std::mutex> guard(mutex);
          latest = message;
          stamp = now();
          ++valid;
          if (emergency_stop(g1_walkrunstop_core::remote(message.wireless_remote()))) stop_seen = true;
        },
        1);
    lowcmd.InitChannel(
        [this](const void* data) {
          std::lock_guard<std::mutex> guard(mutex);
          last_command = *static_cast<const Command*>(data);
          ++raw;
          if (own_active && std::find(own_checksums.begin(), own_checksums.end(), last_command.crc()) == own_checksums.end())
            ++foreign;
        },
        1);
    usercmd.InitChannel([this](const void*) { ++user; }, 1);
  }
  State snapshot(double& age) {
    std::lock_guard<std::mutex> guard(mutex);
    age = now() - stamp;
    return latest;
  }
  Command command() {
    std::lock_guard<std::mutex> guard(mutex);
    return last_command;
  }
  void remember(const Command& command) {
    std::lock_guard<std::mutex> guard(mutex);
    own_active = true;
    own_checksums.push_back(command.crc());
    while (own_checksums.size() > 128) own_checksums.pop_front();
  }
};

soup7::Sensors read_sensors(const State& message, double age) {
  if (age < 0 || age > 0.04 || message.mode_machine() != 5 || message.motor_state().size() < 29)
    throw std::runtime_error("state stale or G1 29-joint contract changed");
  soup7::Sensors s;
  for (int j = 0; j < 29; ++j) {
    s.q[j] = message.motor_state()[j].q();
    s.dq[j] = message.motor_state()[j].dq();
    if (!std::isfinite(s.q[j]) || !std::isfinite(s.dq[j])) throw std::runtime_error("invalid joint state");
  }
  s.quaternion = message.imu_state().quaternion();
  s.gyro = message.imu_state().gyroscope();
  soup7::projected_gravity(s.quaternion);
  return s;
}
g1_walkrunstop_core::Sensors core_sensors(const soup7::Sensors& s) {
  g1_walkrunstop_core::Sensors c;
  c.q = s.q;
  c.dq = s.dq;
  c.quaternion = s.quaternion;
  c.gyro = s.gyro;
  return c;
}

inline float deadband(float v) {
  v = std::clamp(v, -1.f, 1.f);
  return std::abs(v) <= .08f ? 0.f : std::copysign((std::abs(v) - .08f) / .92f, v);
}
// 摇杆 → [vx, vy, wz]: 左摇杆前后 = vx (前 0..vx_max, 后 0..0.5), 左右 = vy (±0.3), 右摇杆左右 = wz (±wz_max)
std::array<float, 3> joystick(const g1_walkrunstop_core::Remote& r, float vx_max, float wz_max) {
  if (!r.valid) return {};
  const float x = deadband(r.ly), y = -deadband(r.lx), yaw = -deadband(r.rx);
  return {x >= 0 ? x * vx_max : -x * contract::command_min[0], y * contract::command_max[1], yaw * wz_max};
}

const char* mode_name(int mode) { return mode == 0 ? "Passive" : mode == 1 ? "Stand" : "Policy"; }

void write_pgm(const std::filesystem::path& path, const std::vector<float>& depth_m) {
  std::ofstream f(path, std::ios::binary);
  f << "P5\n" << contract::depth_w << ' ' << contract::depth_h << "\n255\n";
  for (float d : depth_m) {
    const float x = soup7::preprocess_depth(d) + 0.5f;  // 0 近 .. 1 远/无效
    f.put(char(std::lround(std::clamp(1.f - x, 0.f, 1.f) * 255)));
  }
}

int main(int argc, char** argv) {
  std::cout << std::unitbuf;
  if (argc < 5 || (std::string(argv[1]) != "--audit" && std::string(argv[1]) != "--arm")) {
    std::cerr << "usage: controller --audit|--arm MODEL NETWORK SESSION_DIR [--vx_max V] [--wz_max W] [--cam_pitch_up DEG] [--heading_hold 0|1]\n";
    return 2;
  }
  float vx_max = 1.0f, wz_max = 0.8f, cam_pitch_up = 0.0f, heading_hold = 1.0f;
  for (int i = 5; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    const float v = std::stof(argv[i + 1]);
    if (k == "--vx_max") vx_max = v;
    else if (k == "--wz_max") wz_max = v;
    else if (k == "--cam_pitch_up") cam_pitch_up = v;
    else if (k == "--heading_hold") heading_hold = v;
    else {
      std::cerr << "unknown option " << k << "\n";
      return 2;
    }
  }
  if (!(vx_max > 0 && vx_max <= contract::command_max[0]) || !(wz_max > 0 && wz_max <= contract::command_max[2])) {
    std::cerr << "vx_max must be in (0,1.5], wz_max in (0,1.0]\n";
    return 2;
  }
  if (!(cam_pitch_up >= -10 && cam_pitch_up <= 10)) {
    std::cerr << "cam_pitch_up must be in [-10,10] deg\n";
    return 2;
  }
  const bool takeover = std::string(argv[1]) == "--arm";
  std::unique_ptr<unitree::robot::ChannelPublisher<Command>> publisher;
  std::unique_ptr<unitree::robot::b2::MotionSwitcherClient> motion;
  std::unique_ptr<Receiver> receiver;
  std::unique_ptr<ProcessLock> process_lock;
  soup7::Sensors last_good{};
  bool released = false, have_state = false;
  int result = 1;
  const std::filesystem::path directory = argv[4];
  try {
    soup7::Policy policy(argv[2]);
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    if (std::filesystem::exists(directory)) throw std::runtime_error("session directory exists");
    std::filesystem::create_directories(directory);
    d435::Camera camera((directory / "camera.json").string(), cam_pitch_up);
    if (takeover) process_lock = std::make_unique<ProcessLock>();
    unitree::robot::ChannelFactory::Instance()->Init(0, argv[3]);
    receiver = std::make_unique<Receiver>();
    const double warmup = now();
    while (receiver->valid.load() == 0) {
      if (now() - warmup > 5) throw std::runtime_error("lowstate warmup timeout");
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::this_thread::sleep_for(std::chrono::seconds(1));
    double age = 0;
    auto message = receiver->snapshot(age);
    last_good = read_sensors(message, age);
    have_state = true;
    const double cam_warmup = now();
    while (camera.age() > .05) {
      if (now() - cam_warmup > 5) throw std::runtime_error("depth warmup timeout");
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));  // 等自动曝光稳定

    // ---- 预检: 用实时传感器 + 深度空跑 50 步网络 (零指令, 不发电机指令)
    std::vector<float> depth_m;
    double depth_stamp = 0;
    soup7::Obs obs{};
    std::array<float, 29> last_action{};
    double lat_sum = 0, lat_max = 0, act_max = 0, delta_max = 0, valid_min = 1;
    float rough_last = 0;
    for (int k = 0; k < 50; ++k) {
      message = receiver->snapshot(age);
      const auto s = read_sensors(message, age);
      if (k % 2 == 0) {
        const auto valid = camera.sample(depth_m, depth_stamp);
        valid_min = std::min(valid_min, double(valid) / contract::depth_dim);
      }
      soup7::build_obs(obs, s, {0, 0, 0}, last_action, k * 0.02, depth_m);
      last_action = policy.step(obs);
      lat_sum += policy.latency_ms();
      lat_max = std::max(lat_max, policy.latency_ms());
      rough_last = policy.rough();
      const auto tgt = soup7::targets(last_action);
      for (int j = 0; j < 29; ++j) {
        act_max = std::max(act_max, double(std::abs(last_action[j])));
        delta_max = std::max(delta_max, double(std::abs(tgt[j] - contract::q0[j])));
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    policy.reset();
    {
      std::ofstream f(directory / "preflight_depth_m.f32", std::ios::binary);
      f.write(reinterpret_cast<const char*>(depth_m.data()), depth_m.size() * sizeof(float));
      write_pgm(directory / "preflight_depth.pgm", depth_m);
    }
    double depth_mean = 0;
    int depth_valid = 0;
    for (float d : depth_m)
      if (d > 0) {
        depth_mean += d;
        ++depth_valid;
      }
    depth_mean = depth_valid ? depth_mean / depth_valid : 0;

    motion = std::make_unique<unitree::robot::b2::MotionSwitcherClient>();
    motion->SetTimeout(3.f);
    motion->Init();
    unitree::robot::g1::LocoClient loco;
    loco.SetTimeout(3.f);
    loco.Init();
    std::string form, name;
    int fsm = -1;
    if (motion->CheckMode(form, name) != 0) throw std::runtime_error("motion mode query failed");
    const int fsm_result = loco.GetFsmId(fsm);
    float max_kp = 0, max_tau = 0;
    auto native_effort = [&] {
      const auto native_command = receiver->command();
      max_kp = max_tau = 0;
      for (int j = 0; j < 29; ++j) {
        max_kp = std::max(max_kp, std::abs(native_command.motor_cmd()[j].kp()));
        max_tau = std::max(max_tau, std::abs(native_command.motor_cmd()[j].tau()));
      }
    };
    native_effort();
    const auto initial_remote = g1_walkrunstop_core::remote(message.wireless_remote());
    const auto g0 = soup7::projected_gravity(last_good.quaternion);
    std::cout << std::setprecision(4) << "PREFLIGHT service=" << name << " fsm=" << fsm << " fsm_result=" << fsm_result
              << " native_max_kp=" << max_kp << " native_max_tau=" << max_tau << " remote_valid=" << initial_remote.valid
              << " buttons=" << initial_remote.buttons << " user_packets=" << receiver->user.load()
              << " gravity=" << g0[0] << ',' << g0[1] << ',' << g0[2] << " camera_frames=" << camera.frames()
              << " depth_valid_min=" << valid_min << " depth_valid_last=" << double(depth_valid) / contract::depth_dim
              << " depth_mean_m=" << depth_mean << " policy_latency_ms_mean=" << lat_sum / 50
              << " policy_latency_ms_max=" << lat_max << " zero_cmd_action_max=" << act_max
              << " zero_cmd_target_delta_max=" << delta_max << " scan_rough=" << rough_last
              << " governor_cap=" << contract::governor_cap(rough_last) << " vx_max=" << vx_max << " wz_max=" << wz_max
              << '\n';
    if (lat_max > 15) throw std::runtime_error("policy inference too slow (>15ms)");
    if (valid_min < 0.15) throw std::runtime_error("too few valid depth pixels (camera blocked?)");
    if (!takeover) {
      std::cout << "AUDIT_DONE (no motor command was sent)\n";
      std::cout.flush();
      std::_Exit(0);
    }

    // ---- 接管: 与本机已验证流程一致 (ai 服务 → 阻尼 → 释放 → 通道静默 → 发阻尼帧)
    if (!initial_remote.valid) throw std::runtime_error("wireless remote invalid before raw takeover");
    auto action = startup::native_action(name, fsm_result, fsm, max_kp, max_tau, receiver->user.load());
    if (action == startup::NativeAction::Reject) throw std::runtime_error("native ownership preflight rejected");
    if (action == startup::NativeAction::RequestDamping) {
      bool damped = false;
      for (int n = 0; n < 30 && running; ++n) {
        const int request = loco.Damp();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        const int mode_result = motion->CheckMode(form, name);
        const int query = loco.GetFsmId(fsm);
        native_effort();
        std::cout << "PREPARE_DAMP request=" << request << " mode_result=" << mode_result << " service=" << name
                  << " query=" << query << " fsm=" << fsm << '\n';
        if (mode_result == 0 &&
            startup::native_action(name, query, fsm, max_kp, max_tau, receiver->user.load()) ==
                startup::NativeAction::ReleaseMode) {
          damped = true;
          break;
        }
      }
      if (!damped) throw std::runtime_error("native damping preparation failed");
      action = startup::NativeAction::ReleaseMode;
    }
    if (!name.empty()) {
      if (action != startup::NativeAction::ReleaseMode) throw std::runtime_error("native service is not releasable");
      if (motion->ReleaseMode() != 0) throw std::runtime_error("native service release rejected");
      released = true;
      bool empty = false;
      for (int n = 0; n < 30 && running; ++n) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (motion->CheckMode(form, name) == 0 && name.empty()) {
          empty = true;
          break;
        }
      }
      if (!empty) throw std::runtime_error("native service did not release");
    }
    const auto raw_before = receiver->raw.load();
    const auto user_before = receiver->user.load();
    std::this_thread::sleep_for(std::chrono::seconds(1));
    if (receiver->raw.load() != raw_before || receiver->user.load() != user_before)
      throw std::runtime_error("command channels did not become silent");

    message = receiver->snapshot(age);
    last_good = read_sensors(message, age);
    publisher = std::make_unique<unitree::robot::ChannelPublisher<Command>>("rt/lowcmd");
    publisher->InitChannel();
    auto first_damping = g1_walkrunstop_core::damping(core_sensors(last_good));
    receiver->remember(first_damping);
    if (!publisher->Write(first_damping)) throw std::runtime_error("initial raw damping publication failed");
    if (!startup::remote_enabled(name.empty(), true, 1)) throw std::runtime_error("remote enabled before takeover");

    // ---- 主循环 500Hz 发指令, 50Hz 策略
    const double started = now();
    double last_policy_tick = started - .02, last_status = 0, last_loop = started;
    double mode_started = started, stable_since = 0;
    int mode = 0;
    bool policy_stage = false, stand_ready = false;
    std::string fault;
    std::size_t sent = 1, cycles = 0, overruns = 0, policy_steps = 0, stage_steps = 0;
    std::uint16_t last_buttons = initial_remote.buttons;
    std::array<float, 29> anchor = last_good.q, policy_anchor = last_good.q, policy_target = last_good.q;
    std::array<float, 3> cmd{}, cmd_ramped{};
    float yaw_ref = 0.f, hold_i = 0.f;
    float rough = 0, cap = 1.5f;
    std::size_t depth_valid_now = 0;
    std::vector<float> depth_new;
    double stale_since = 0;
    double depth_age_ms = 0, tilt = 0, speed = 0, transition = 0;
    standfix::Output held;
    held.target = last_good.q;
    for (int j = 0; j < 29; ++j) {
      held.stiffness[j] = float(standfix::kp[j]);
      held.damping[j] = float(standfix::kd[j]);
    }
    std::ofstream trace(directory / "control.csv");
    trace << "t,mode,state_age_ms,joy_vx,joy_vy,joy_wz,cmd_vx,cmd_vy,cmd_wz,rough,cap,tilt_deg,max_joint_speed,"
             "stand_ready,transition,latency_ms,depth_age_ms,depth_valid\n";
    std::ofstream records(directory / "policy_records.f32", std::ios::binary);
    std::ofstream depth_records(directory / "depth_records.f32", std::ios::binary);
    std::ofstream camera_events(directory / "camera_events.csv");
    camera_events << "t,event,value,valid\n";
    auto append = [](std::ofstream& f, const auto& values) {
      f.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    };
    std::cout << "CONTROL_READY policy=sB_depth36x64 interface=debug/rawcmd state=RawDamping "
                 "A=q0x2s+ZeroCmdPolicyx2s R1=JoystickPolicy R2_or_L1+R1+Select=Damping vx_max="
              << vx_max << " wz_max=" << wz_max << " cam_pitch_up=" << cam_pitch_up << " heading_hold=" << heading_hold << "\n";
    auto deadline = Clock::now();
    while (running) {
      std::this_thread::sleep_until(deadline);
      deadline += std::chrono::milliseconds(2);
      const double time = now();
      if (time - last_loop > .05) {
        ++overruns;
        deadline = Clock::now() + std::chrono::milliseconds(2);
      }
      last_loop = time;
      message = receiver->snapshot(age);
      const auto sensed = read_sensors(message, age);
      last_good = sensed;
      if (receiver->user.load() != user_before || receiver->foreign.load() != 0)
        throw std::runtime_error("external controller traffic");
      const auto remote = g1_walkrunstop_core::remote(message.wireless_remote());
      const auto intent = soup7_intent(remote, last_buttons);
      last_buttons = remote.buttons;
      const auto g = soup7::projected_gravity(sensed.quaternion);
      tilt = std::acos(std::clamp(-double(g[2]), -1., 1.));
      speed = 0;
      for (float v : sensed.dq) speed = std::max(speed, double(std::abs(v)));

      auto to_passive = [&](const std::string& why) {
        mode = 0;
        fault = why;
        policy_stage = stand_ready = false;
        cmd.fill(0);
        cmd_ramped.fill(0);
        stable_since = 0;
        transition = 0;
      };
      if (intent == Intent::Passive || receiver->stop_seen.exchange(false)) {
        to_passive("remote_stop");
      } else if (intent == Intent::Stand) {
        mode = 1;
        mode_started = time;
        anchor = sensed.q;
        policy_stage = stand_ready = false;
        cmd.fill(0);
        cmd_ramped.fill(0);
        stable_since = 0;
        fault.clear();
        last_policy_tick = time - .02;
      } else if (intent == Intent::Policy) {
        if (mode == 1 && stand_ready) {
          mode = 2;
          fault.clear();
        } else if (mode != 2) {
          fault = "press A and wait for stand_ready";
        }
      }
      // 摔倒保护: 策略阶段躯干倾斜 > 45° → 阻尼
      if (mode != 0 && policy_stage && tilt > 45 * kPi / 180) to_passive("fall_detected_tilt>45deg");

      // soup7 站立时也一直原地踏步 (步态相位常驻), 关节速度不会降下来 → 只看躯干倾角
      const bool quiet = tilt < 10 * kPi / 180;
      if (mode == 1 && policy_stage && stage_steps * 0.02 >= standfix::prepare_s && quiet) {
        if (stable_since == 0) stable_since = time;
      } else if (mode == 1) {
        stable_since = 0;
        stand_ready = false;
      }
      if (mode == 1 && stable_since > 0 && time - stable_since >= 1.) stand_ready = true;

      if (mode != 0 && time - last_policy_tick >= .0195) {
        last_policy_tick = time;
        if (mode == 1 && !policy_stage && time - mode_started < standfix::prepare_s) {
          held = standfix::stand(anchor, time - mode_started);  // 先平滑到训练默认姿态
          transition = .5 * standfix::blend(time - mode_started, standfix::prepare_s);
        } else {
          if (mode == 1 && !policy_stage) {  // 策略回合开始: GRU/相位/上一动作清零
            policy_stage = true;
            policy_anchor = sensed.q;
            policy.reset();
            last_action.fill(0);
            stage_steps = 0;
            stable_since = 0;
          }
          // 深度 25Hz: 每 2 个策略步取一帧新图。相机掉线 (帧龄 >150ms 或有效像素 <15%) 时沿用上一帧好图,
          // 摇杆指令强制归零 (原地踏步), 后台看门狗重启相机; 连续 10s 没恢复 → 阻尼
          if (stage_steps % 2 == 0 || depth_m.empty()) {
            double stamp = 0;
            const auto valid = camera.sample(depth_new, stamp);
            const double age_ms = stamp > 0 ? (d435::now() - stamp) * 1000 : 1e9;
            const bool good = age_ms <= 150 && valid >= std::size_t(0.15 * contract::depth_dim);
            if (good || depth_m.empty()) {
              if (!good && depth_m.empty()) throw std::runtime_error("no usable depth at policy start");
              depth_m.swap(depth_new);
              depth_stamp = stamp;
              depth_valid_now = valid;
              if (stale_since > 0) camera_events << time - started << ",recovered," << time - stale_since << '\n';
              stale_since = 0;
            } else if (stale_since == 0) {
              stale_since = time;
              camera_events << time - started << ",stale," << age_ms << ',' << valid << '\n';
            }
            depth_age_ms = (d435::now() - depth_stamp) * 1000;
          }
          const bool camera_stale = stale_since > 0;
          if (camera_stale && time - stale_since > 10.0) {
            to_passive("camera_lost>10s");  // 本周期之后 mode=0 → 发阻尼帧
          }
          // 指令: 摇杆 → 斜率限制 → 地形限速 (用上一步 scan_pred 的起伏)
          std::array<float, 3> joy{};
          if (mode == 2 && !camera_stale) joy = joystick(remote, vx_max, wz_max);
          if (mode != 0) fault = camera_stale ? "camera_stale_holding" : (fault == "camera_stale_holding" ? "" : fault);
          // 线速度斜率 2.0 m/s² (与 MuJoCo 验收 --acc_lim 2.0 相同); 松杆减速进 |v|<0.1 死区直接归零 (训练里 |v|<0.1 即零指令)
          const std::array<float, 3> rate = {2.0f * 0.02f, 2.0f * 0.02f, 2.0f * 0.02f};
          for (int j = 0; j < 3; ++j) cmd_ramped[j] += std::clamp(joy[j] - cmd_ramped[j], -rate[j], rate[j]);
          if (joy[0] == 0.f && joy[1] == 0.f && std::hypot(cmd_ramped[0], cmd_ramped[1]) < 0.1f) {
            cmd_ramped[0] = 0.f;
            cmd_ramped[1] = 0.f;
          }
          cmd = cmd_ramped;
          // 航向保持 (与训练里的航向指令模式一致): 右摇杆不给转向、但在走 → wz = 2.0·航向误差 (限幅 ±0.5);
          // 其他时候 (转向中 / 站着) 记住当前航向。站着时指令保持全零 → 策略静止站立
          {
            const auto& qq = sensed.quaternion;  // w x y z
            const float yaw_now = std::atan2(2.f * (qq[0] * qq[3] + qq[1] * qq[2]), 1.f - 2.f * (qq[2] * qq[2] + qq[3] * qq[3]));
            const bool moving = std::abs(cmd[0]) > 0.05f || std::abs(cmd[1]) > 0.05f;
            if (heading_hold > 0.5f && mode == 2 && joy[2] == 0.f && std::abs(cmd_ramped[2]) < 1e-3f && moving) {
              const float err = std::remainder(yaw_ref - yaw_now, float(2 * M_PI));
              // PI: Kp 2.0, Ki 1.0 (积分限幅 ±0.25 rad·s), 与 MuJoCo 验收 HOLD_KI=1 相同。
              // 积分项抵消策略自身的转向偏置 (纯 P 时 1 m/s 直走 14s 横向偏 0.48m, PI 时 0.04m)
              hold_i = std::clamp(hold_i + err * 0.02f, -0.25f, 0.25f);
              cmd[2] = std::clamp(2.0f * err + 1.0f * hold_i, -0.5f, 0.5f);
            } else {
              yaw_ref = yaw_now;
              hold_i = 0.f;
            }
          }
          cap = contract::governor_cap(rough);
          if (cmd[0] > 0) cmd[0] = std::min(cmd[0], cap);
          soup7::build_obs(obs, sensed, cmd, last_action, stage_steps * 0.02, depth_m);
          const auto raw_action = policy.step(obs);
          rough = policy.rough();
          policy_target = soup7::targets(raw_action);
          if (mode == 1) {
            held = standfix::handover(policy_anchor, policy_target, stage_steps * 0.02, standfix::prepare_s);
            transition = .5 + .5 * standfix::blend(stage_steps * 0.02, standfix::prepare_s);
          } else {
            held.target = policy_target;
            for (int j = 0; j < 29; ++j) {
              held.stiffness[j] = float(contract::kp[j]);
              held.damping[j] = float(contract::kd[j]);
            }
            transition = 1;
          }
          last_action = raw_action;  // 网络原始输出 (Isaac 顺序), 不是插值后的目标
          ++stage_steps;
          ++policy_steps;
          std::array<float, 29> torque{};
          for (int j = 0; j < 29; ++j) torque[j] = message.motor_state()[j].tau_est();
          const std::array<float, 12> scalars = {float(time - started), float(mode), joy[0], joy[1], joy[2],
                                                 rough, cap, float(policy.latency_ms()), float(depth_age_ms),
                                                 float(depth_valid_now), float(tilt), float(stage_steps)};
          append(records, scalars);
          append(records, sensed.q);
          append(records, sensed.dq);
          append(records, sensed.quaternion);
          append(records, sensed.gyro);
          append(records, cmd);
          append(records, raw_action);
          append(records, held.target);
          append(records, torque);
          if (stage_steps % 10 == 1) {  // 5Hz 保存重采样后的深度 (米)
            const std::array<float, 1> ts = {float(time - started)};
            append(depth_records, ts);
            append(depth_records, depth_m);
          }
          trace << time - started << ',' << mode_name(mode) << ',' << age * 1000 << ',' << joy[0] << ',' << joy[1]
                << ',' << joy[2] << ',' << cmd[0] << ',' << cmd[1] << ',' << cmd[2] << ',' << rough << ',' << cap
                << ',' << tilt * 180 / kPi << ',' << speed << ',' << stand_ready << ',' << transition << ','
                << policy.latency_ms() << ',' << depth_age_ms << ',' << depth_valid_now << '\n';
        }
      }

      auto output = g1_walkrunstop_core::damping(core_sensors(sensed));
      if (mode != 0)
        for (int j = 0; j < 29; ++j) {
          auto& motor = output.motor_cmd()[j];
          motor.q() = held.target[j];
          motor.kp() = held.stiffness[j];
          motor.kd() = held.damping[j];
        }
      output.crc() = g1_walkrunstop_core::checksum(output);
      receiver->remember(output);
      if (!publisher->Write(output)) throw std::runtime_error("motor publication failed");
      ++sent;
      ++cycles;
      if (time - last_status >= .5) {
        std::ofstream st(directory / "status.tmp");
        st << std::setprecision(6) << "{\"pid\":" << getpid() << ",\"mode\":" << std::quoted(mode_name(mode))
           << ",\"fault\":" << std::quoted(fault) << ",\"stand_ready\":" << (stand_ready ? "true" : "false")
           << ",\"cmd\":[" << cmd[0] << ',' << cmd[1] << ',' << cmd[2] << "],\"rough\":" << rough << ",\"cap\":" << cap
           << ",\"tilt_deg\":" << tilt * 180 / kPi << ",\"policy_latency_ms\":" << policy.latency_ms()
           << ",\"depth_age_ms\":" << depth_age_ms << ",\"depth_valid\":" << depth_valid_now
           << ",\"policy_steps\":" << policy_steps << ",\"commands_sent\":" << sent << ",\"loop_overruns\":" << overruns
           << ",\"camera_restarts\":" << camera.restarts() << ",\"camera_restarting\":" << (camera.restarting() ? "true" : "false") << ",\"vx_max\":" << vx_max << ",\"cam_pitch_up\":" << cam_pitch_up << "}\n";
        st.close();
        std::filesystem::rename(directory / "status.tmp", directory / "status.json");
        trace.flush();
        records.flush();
        depth_records.flush();
        camera_events.flush();
        last_status = time;
      }
    }
    result = 0;
  } catch (const std::exception& error) {
    std::cerr << "CONTROLLER_FAIL " << error.what() << '\n';
    if (std::filesystem::exists(directory)) {
      std::ofstream failure(directory / "failure.json");
      failure << "{\"error\":" << std::quoted(error.what()) << "}\n";
    }
  }

  // 退出: 0.5s 阻尼帧, 然后把控制权还给 ai 服务并请求阻尼
  if (publisher && receiver && have_state) {
    auto damping = g1_walkrunstop_core::damping(core_sensors(last_good));
    for (int n = 0; n < 250; ++n) {
      receiver->remember(damping);
      publisher->Write(damping);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    publisher->CloseChannel();
  }
  if (released && motion && (!receiver || receiver->foreign.load() == 0) && (!receiver || receiver->user.load() == 0)) {
    const int restore = motion->SelectMode("ai");
    std::cout << "RESTORE_AI result=" << restore << '\n';
    std::string form, name;
    bool restored = false;
    for (int n = 0; n < 10; ++n) {
      if (motion->CheckMode(form, name) == 0 && name == "ai") {
        restored = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (restored) {
      unitree::robot::g1::LocoClient loco;
      loco.SetTimeout(2.f);
      loco.Init();
      int fsm = -1;
      for (int n = 0; n < 5; ++n) {
        const int request = loco.Damp();
        const int query = loco.GetFsmId(fsm);
        std::cout << "RESTORE_DAMP request=" << request << " query=" << query << " fsm=" << fsm << '\n';
        if (query == 0 && fsm == 1) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
    }
  }
  std::cout.flush();
  std::cerr.flush();
  std::_Exit(result);
}
