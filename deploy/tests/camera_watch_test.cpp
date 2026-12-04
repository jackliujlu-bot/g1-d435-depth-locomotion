// 相机掉线恢复测试 (不涉及电机): 打开相机 → 2s 后对相机发硬件复位模拟掉线 → 测多久重新出图
#include "../depth_d435.hpp"
#include <cstdio>
#include <cstdlib>
int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  d435::Camera cam("/tmp/camera_watch_test.json");
  std::this_thread::sleep_for(std::chrono::seconds(2));
  std::printf("before: age=%.3fs frames=%zu\n", cam.age(), cam.frames());
  cam.debug_hardware_reset();  // 模拟 USB 掉线
  std::printf("hardware reset sent\n");
  const double t0 = d435::now();
  double lost = -1, back = -1;
  while (d435::now() - t0 < 30) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const double a = cam.age();
    if (lost < 0 && a > 0.15) lost = d435::now() - t0;
    if (lost >= 0 && a < 0.05) { back = d435::now() - t0; break; }
  }
  std::vector<float> d; double st;
  const auto valid = cam.sample(d, st);
  std::printf("stream lost at +%.2fs, back at +%.2fs (outage %.2fs), restarts=%d, valid=%zu/2304\n", lost, back,
              back - lost, cam.restarts(), valid);
  std::printf(back > 0 && back - lost < 10 ? "WATCH_PASS\n" : "WATCH_FAIL\n");
  return 0;
}
