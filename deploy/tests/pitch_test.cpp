// 俯仰补偿几何检查: 合成"真机相机比标称朝上 5°"拍到的水平地面 (相机高 1.2 m) Z16 图,
// 用 pitch_up=5 重采样后, 应与标称相机 (俯 47.6°) 直接看同一地面的理想 z 深度一致。
#include "../depth_d435.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  const int W = 480, H = 270;
  const double fx = 240.0 / std::tan(43.5 * M_PI / 180) , fy = fx, ppx = 239.5, ppy = 134.5;
  const float scale = 0.0001f;
  const double h = 1.2, nom = 0.8307767239493009, up = 5.0 * M_PI / 180, real = nom - up;
  // 相机坐标 (x 右, y 下, z 前) 的射线 → 世界高度分量: 俯角 p 时, 前向 = (cos p, -sin p), 下 = (-sin p, -cos p) [前, 上]
  auto floor_z = [&](double a, double b, double p) {  // 射线 (a,b,1) 打到地面时的 z 深度, 打不到返回 0
    const double upc = -std::sin(p) * 1.0 - std::cos(p) * b;  // 上方向分量 (每单位 z)
    if (upc >= -1e-6) return 0.0;
    return h / -upc;
  };
  std::vector<std::uint16_t> raw(W * H);
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u) {
      const double z = floor_z((u + 0.5 - ppx - 0.5) / fx, (v - ppy) / fy, real);
      raw[v * W + u] = (z > 0 && z < 6.0) ? std::uint16_t(z / scale) : 0;
    }
  const int th = contract::depth_h, tw = contract::depth_w;
  const double ft = (tw / 2.0) / std::tan(contract::depth_hfov_rad / 2.0);
  double err0 = 0, err5 = 0;
  int n = 0;
  for (int pass = 0; pass < 2; ++pass) {
    d435::Remap m;
    m.build(fx, fy, ppx, ppy, W, H, pass ? 5.0 : 0.0);
    std::vector<float> out;
    m.apply(raw.data(), W, scale, out);
    double e = 0;
    int cnt = 0;
    for (int v = th / 3; v < th - 3; ++v)  // 地面区域, 避开被夹到边缘的最下几行
      for (int u = 10; u < tw - 10; ++u) {
        const double want = floor_z((u + 0.5 - tw / 2.0) / ft, (v + 0.5 - th / 2.0) / ft, nom);
        if (want <= 0 || want > 3.0 || out[v * tw + u] <= 0) continue;
        e += std::pow(out[v * tw + u] - want, 2);
        ++cnt;
      }
    (pass ? err5 : err0) = std::sqrt(e / cnt);
    n = cnt;
    if (pass) std::printf("clamped=%zu\n", m.clamped);
  }
  std::printf("floor rms vs nominal camera: no_comp=%.3f m  comp5=%.4f m  (n=%d)\n", err0, err5, n);
  const bool ok = err5 < 0.01 && err0 > 0.05;
  std::printf(ok ? "PITCH_PASS\n" : "PITCH_FAIL\n");
  return ok ? 0 : 1;
}
