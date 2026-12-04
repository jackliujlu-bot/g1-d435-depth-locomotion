// 离线回放: 用 MuJoCo sim2sim (Python/PyTorch) 记录的每步传感器 + 深度, 走控制器同一套
// build_obs / Policy::step / targets, 比较动作和 scan 起伏。验证关节映射、观测拼接、深度预处理、GRU 隐状态传递和 ONNX 推理。
//   replay_test policy.onnx ref.f32
// ref.f32 每行 2403 个 float: q[29] dq[29] (SDK 顺序) quat[4] gyro[3] cmd[3] k[1] depth_m[2304] action[29] rough[1]
#include "../policy_soup7.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: replay_test MODEL REF.f32\n";
    return 2;
  }
  constexpr int row = 29 + 29 + 4 + 3 + 3 + 1 + contract::depth_dim + 29 + 1;
  std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
  const std::size_t bytes = f.tellg();
  if (bytes % (row * sizeof(float))) {
    std::cerr << "bad ref size\n";
    return 2;
  }
  const std::size_t n = bytes / (row * sizeof(float));
  std::vector<float> data(n * row);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(data.data()), bytes);

  soup7::Policy policy(argv[1]);
  soup7::Obs obs{};
  std::array<float, 29> last{};
  double max_err = 0, max_rough_err = 0, lat = 0, lat_max = 0;
  for (std::size_t t = 0; t < n; ++t) {
    const float* r = data.data() + t * row;
    soup7::Sensors s;
    std::copy_n(r, 29, s.q.begin());
    std::copy_n(r + 29, 29, s.dq.begin());
    std::copy_n(r + 58, 4, s.quaternion.begin());
    std::copy_n(r + 62, 3, s.gyro.begin());
    const std::array<float, 3> cmd = {r[65], r[66], r[67]};
    const double k = r[68];
    std::vector<float> depth(r + 69, r + 69 + contract::depth_dim);
    const float* ref_action = r + 69 + contract::depth_dim;
    const float ref_rough = ref_action[29];
    soup7::build_obs(obs, s, cmd, last, k * 0.02, depth);
    const auto a = policy.step(obs);
    for (int j = 0; j < 29; ++j) max_err = std::max(max_err, double(std::abs(a[j] - ref_action[j])));
    max_rough_err = std::max(max_rough_err, double(std::abs(policy.rough() - ref_rough)));
    lat += policy.latency_ms();
    lat_max = std::max(lat_max, policy.latency_ms());
    last = a;
    if (t == 0 || t + 1 == n || t % 100 == 0)
      std::printf("step %zu a0=%.5f ref=%.5f rough=%.4f ref=%.4f\n", t, a[0], ref_action[0], policy.rough(), ref_rough);
  }
  std::printf("REPLAY steps=%zu max_action_err=%.3e max_rough_err=%.3e latency_ms mean=%.2f max=%.2f\n", n, max_err,
              max_rough_err, lat / n, lat_max);
  const bool ok = max_err < 1e-3 && max_rough_err < 1e-3;
  std::printf(ok ? "REPLAY_PASS\n" : "REPLAY_FAIL\n");
  return ok ? 0 : 1;
}
