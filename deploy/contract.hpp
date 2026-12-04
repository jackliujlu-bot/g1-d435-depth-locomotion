#pragma once
// sB 深度端到端策略的部署契约 (来自 policy_meta.yaml, 与 Isaac 训练 / MuJoCo sim2sim 一致)。
// 约定: 带 _isaac 后缀的数组是策略(Isaac)关节顺序; 其余 (q0/kp/kd/scale/lower/upper) 是 SDK 电机顺序,
// 以便复用 control_core.hpp / stand_transition.hpp。
#include <array>
#include <cmath>

namespace contract {
constexpr int n_joints = 29;
// joint_ids_map[i] = Isaac 第 i 个关节对应的 SDK 电机号
constexpr std::array<int, 29> isaac_to_sdk = {0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
                                              16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28};
constexpr std::array<double, 29> q0_isaac = {-0.1, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3,
                                             0.3, 0.3, 0.3, -0.2, -0.2, 0.25, -0.25, 0.0, 0.0, 0.0,
                                             0.0, 0.97, 0.97, 0.15, -0.15, 0.0, 0.0, 0.0, 0.0};
constexpr std::array<double, 29> to_sdk(const std::array<double, 29>& isaac) {
  std::array<double, 29> out{};
  for (int i = 0; i < 29; ++i) out[isaac_to_sdk[i]] = isaac[i];
  return out;
}
constexpr std::array<double, 29> q0 = to_sdk(q0_isaac);
constexpr std::array<double, 29> kp = {100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40, 200, 40, 40,
                                       40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40};
constexpr std::array<double, 29> kd = {2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5, 5, 5,
                                       1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
constexpr double action_scale = 0.25;
constexpr std::array<double, 29> scale = {.25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25,
                                          .25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25, .25};
// 关节限位 (SDK 顺序, 沿用本机上一版部署的数值, 仅用于监控/日志, 不裁剪)
constexpr std::array<double, 29> lower = {-2.5307, -1.6236, -2.7576, -0.087267, -0.87267, -0.2618, -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618, -2.618, -1.62, -1.62, -3.0892, -1.5882, -2.618, -1.0472, -1.97222, -1.51443, -1.51443, -3.0892, -2.2515, -2.618, -1.0472, -1.97222, -1.51443, -1.51443};
constexpr std::array<double, 29> upper = {2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618, 2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618, 2.618, 0.52, 0.52, 2.6704, 2.2515, 2.618, 2.0944, 1.97222, 1.61443, 1.61443, 2.6704, 1.5882, 2.618, 2.0944, 1.97222, 1.61443, 1.61443};

// 指令范围 (训练: vx [-0.5,1.5], vy [-0.3,0.3], wz [-1,1]); vx 上限运行时可用 --vx_max 再收紧
constexpr std::array<float, 3> command_min = {-0.5f, -0.3f, -1.0f};
constexpr std::array<float, 3> command_max = {1.5f, 0.3f, 1.0f};

// 观测
constexpr int prop_dim = 98;
constexpr int depth_h = 36, depth_w = 64, depth_dim = depth_h * depth_w;
constexpr int obs_dim = prop_dim + depth_dim;  // 2402
constexpr int hidden = 256;
constexpr int scan_dim = 278;
constexpr double gait_period = 0.8;
constexpr float depth_near = 0.3f, depth_far = 3.0f;
constexpr double depth_hfov_rad = 87.0 * 3.14159265358979323846 / 180.0;

// 地形限速: rough = max(scan_pred)-min(scan_pred); <=0.12 → 1.5 m/s, >=0.30 → 0.6 m/s, 线性; 只限前进
inline float governor_cap(float rough) {
  float k = (rough - 0.12f) / (0.30f - 0.12f);
  k = k < 0 ? 0 : (k > 1 ? 1 : k);
  return 1.5f + (0.6f - 1.5f) * k;
}

constexpr bool valid_mapping() {
  std::array<bool, 29> seen{};
  for (int j : isaac_to_sdk) {
    if (j < 0 || j >= 29 || seen[j]) return false;
    seen[j] = true;
  }
  return true;
}
static_assert(valid_mapping(), "joint mapping must be bijective");
}  // namespace contract
