// 深度重采样几何检查: 用 D435 480x270 的典型内参合成一张 "相机前方 z=1.5m 平面 + 左半边 z=1.0m" 的 Z16 图,
// 检查重采样到 36x64 后数值与几何一致 (平面 z 深度不随像素变化), 以及左右/上下方向没有翻转。
#include "../depth_d435.hpp"

#include <cstdio>
#include <vector>

int main() {
  const int W = 480, H = 270;
  const float fx = 240.0f * 0.98f, fy = fx, ppx = 239.5f, ppy = 134.5f, scale = 0.001f;
  std::vector<std::uint16_t> raw(W * H);
  for (int v = 0; v < H; ++v)
    for (int u = 0; u < W; ++u) {
      float z = 1.5f;
      if (u < W / 2) z = 1.0f;          // 图像左半边 (机器人左侧) 更近
      if (v > H * 3 / 4) z = 0.f;       // 最下面 1/4 无效
      raw[v * W + u] = std::uint16_t(z / scale);
    }
  d435::Remap m;
  m.build(fx, fy, ppx, ppy, W, H);
  std::size_t inside = 0;
  for (int s : m.su) inside += s >= 0;
  std::vector<float> out;
  const auto valid = m.apply(raw.data(), W, scale, out);
  const int h = contract::depth_h, w = contract::depth_w;
  const float left = out[(h / 4) * w + 5], right = out[(h / 4) * w + w - 6], bottom = out[(h - 2) * w + w / 2];
  std::printf("inside=%zu valid=%zu left=%.3f right=%.3f bottom=%.3f\n", inside, valid, left, right, bottom);
  // 目标 vfov 56.2° 对应源图 v 方向范围; 下 1/4 无效 → 目标底部若干行无效
  const bool ok = inside == std::size_t(h * w) && std::abs(left - 1.0f) < 1e-3 && std::abs(right - 1.5f) < 1e-3 &&
                  bottom == 0.f;
  std::printf(ok ? "REMAP_PASS\n" : "REMAP_FAIL\n");
  return ok ? 0 : 1;
}
