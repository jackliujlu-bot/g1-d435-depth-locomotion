#pragma once
// soup7 观测构造 + ONNX 推理 (不依赖 SDK/相机, 控制器和离线回放测试共用同一份代码)。
#include "contract.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace soup7 {

struct Sensors {  // SDK 电机顺序
  std::array<float, 29> q{}, dq{};
  std::array<float, 4> quaternion{};  // w x y z (骨盆 IMU)
  std::array<float, 3> gyro{};        // 机体系 rad/s
};

inline std::array<float, 3> projected_gravity(const std::array<float, 4>& quat) {
  double n = 0;
  for (float v : quat) n += double(v) * v;
  n = std::sqrt(n);
  if (!std::isfinite(n) || n < .5 || n > 1.5) throw std::runtime_error("invalid IMU quaternion");
  const double w = quat[0] / n, x = quat[1] / n, y = quat[2] / n, z = quat[3] / n;
  // R^T * (0,0,-1)
  return {float(2 * (w * y - x * z)), float(-2 * (y * z + w * x)), float(2 * (x * x + y * y) - 1)};
}

// 深度预处理 (与 mdp_depth.preprocess_depth 一致): 无效/过近 → far, 裁剪, 归一化到 [-0.5, 0.5]
inline float preprocess_depth(float d) {
  if (!std::isfinite(d) || d < contract::depth_near) d = contract::depth_far;
  d = std::min(std::max(d, contract::depth_near), contract::depth_far);
  return (d - contract::depth_near) / (contract::depth_far - contract::depth_near) - 0.5f;
}

using Obs = std::array<float, contract::obs_dim>;

// depth_m: 36x64 行优先, 米 (z 深度), 0 表示无效
inline void build_obs(Obs& obs, const Sensors& s, const std::array<float, 3>& command,
                      const std::array<float, 29>& last_action, double phase_time,
                      const std::vector<float>& depth_m) {
  if (depth_m.size() != std::size_t(contract::depth_dim)) throw std::runtime_error("depth size mismatch");
  const auto g = projected_gravity(s.quaternion);
  for (int j = 0; j < 3; ++j) {
    obs[j] = 0.2f * s.gyro[j];
    obs[3 + j] = g[j];
    obs[6 + j] = command[j];
  }
  for (int i = 0; i < 29; ++i) {
    const int m = contract::isaac_to_sdk[i];
    obs[9 + i] = float(s.q[m] - contract::q0_isaac[i]);
    obs[38 + i] = 0.05f * s.dq[m];
    obs[67 + i] = last_action[i];
  }
  const double ph = std::fmod(phase_time, contract::gait_period) / contract::gait_period;
  obs[96] = float(std::sin(2 * M_PI * ph));
  obs[97] = float(std::cos(2 * M_PI * ph));
  for (int k = 0; k < contract::depth_dim; ++k) obs[contract::prop_dim + k] = preprocess_depth(depth_m[k]);
  for (float v : obs)
    if (!std::isfinite(v)) throw std::runtime_error("nonfinite observation");
}

// q_target (SDK 顺序) = q0 + 0.25 * action (action 为 Isaac 顺序)
inline std::array<float, 29> targets(const std::array<float, 29>& action) {
  std::array<float, 29> out{};
  for (int i = 0; i < 29; ++i) {
    const int m = contract::isaac_to_sdk[i];
    out[m] = float(contract::q0_isaac[i] + contract::action_scale * action[i]);
    if (!std::isfinite(out[m])) throw std::runtime_error("nonfinite target");
  }
  return out;
}

class Policy {
 public:
  explicit Policy(const char* model)
      : env_(ORT_LOGGING_LEVEL_WARNING, "g1_soup7"), session_(nullptr),
        memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    options_.SetIntraOpNumThreads(3);
    options_.SetInterOpNumThreads(1);
    session_ = Ort::Session(env_, model, options_);
    Ort::AllocatorWithDefaultOptions a;
    if (session_.GetInputCount() != 2 || session_.GetOutputCount() != 3)
      throw std::runtime_error("ONNX must have inputs (obs,h_in) and outputs (action,h_out,scan_pred)");
    const std::vector<std::string> in_names = {"obs", "h_in"}, out_names = {"action", "h_out", "scan_pred"};
    const std::vector<std::vector<int64_t>> in_shapes = {{1, contract::obs_dim}, {1, 1, contract::hidden}};
    const std::vector<std::vector<int64_t>> out_shapes = {{1, 29}, {1, 1, contract::hidden}, {1, contract::scan_dim}};
    for (int i = 0; i < 2; ++i) {
      auto n = session_.GetInputNameAllocated(i, a);
      auto sh = session_.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
      if (std::string(n.get()) != in_names[i] || sh != in_shapes[i])
        throw std::runtime_error("ONNX input " + std::to_string(i) + " mismatch: " + n.get());
    }
    for (int i = 0; i < 3; ++i) {
      auto n = session_.GetOutputNameAllocated(i, a);
      auto sh = session_.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
      if (std::string(n.get()) != out_names[i] || sh != out_shapes[i])
        throw std::runtime_error("ONNX output " + std::to_string(i) + " mismatch: " + n.get());
    }
    reset();
  }
  void reset() { h_.fill(0.f); }

  // 返回 action (Isaac 顺序, 未缩放); 同时更新 GRU 隐状态和 scan_pred
  std::array<float, 29> step(Obs& obs) {
    const int64_t obs_shape[] = {1, contract::obs_dim};
    const int64_t h_shape[] = {1, 1, contract::hidden};
    std::array<Ort::Value, 2> inputs = {
        Ort::Value::CreateTensor<float>(memory_, obs.data(), obs.size(), obs_shape, 2),
        Ort::Value::CreateTensor<float>(memory_, h_.data(), h_.size(), h_shape, 3)};
    const char* in_names[] = {"obs", "h_in"};
    const char* out_names[] = {"action", "h_out", "scan_pred"};
    const auto t0 = std::chrono::steady_clock::now();
    auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 2, out_names, 3);
    latency_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::array<float, 29> act{};
    std::copy_n(out[0].GetTensorData<float>(), 29, act.begin());
    std::copy_n(out[1].GetTensorData<float>(), contract::hidden, h_.begin());
    const float* sp = out[2].GetTensorData<float>();
    float lo = sp[0], hi = sp[0];
    for (int k = 0; k < contract::scan_dim; ++k) {
      if (!std::isfinite(sp[k])) throw std::runtime_error("nonfinite scan_pred");
      lo = std::min(lo, sp[k]);
      hi = std::max(hi, sp[k]);
    }
    rough_ = hi - lo;
    for (float v : act)
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite action");
    for (float v : h_)
      if (!std::isfinite(v)) throw std::runtime_error("nonfinite hidden state");
    return act;
  }
  float rough() const { return rough_; }
  double latency_ms() const { return latency_ms_; }

 private:
  Ort::Env env_;
  Ort::SessionOptions options_;
  Ort::Session session_;
  Ort::MemoryInfo memory_;
  std::array<float, contract::hidden> h_{};
  float rough_ = 0;
  double latency_ms_ = 0;
};

}  // namespace soup7
