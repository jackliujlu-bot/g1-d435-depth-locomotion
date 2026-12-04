#pragma once
// D435i 深度 → 训练相机 (针孔, 36x64, 水平 FOV 87°, 方像素, z 深度) 的重采样。
// 训练端 Isaac 射线相机每像素一条射线; 这里对每个目标像素中心方向, 取 D435 图上对应位置 3x3 邻域内有效值的中位数,
// 有效值少于 3 个记为 0 (无效 → 预处理成 far, 与训练里的空洞一致)。
#include "contract.hpp"

#include <cstdlib>
#include <librealsense2/rs.hpp>
#include <librealsense2/rsutil.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace d435 {

inline double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Remap {
  // 每个目标像素对应源图像素中心 (整数), -1 表示超出视野
  std::vector<int> su, sv;
  // 俯仰补偿: 真机相机比训练标称角度朝上 pitch_up 度时, 按标称相机重新投影。
  // zs = 源图 z 深度换算到标称相机 z 深度的系数; clamped = 落在源图视野外、用最近边缘像素代替的目标像素数
  std::vector<float> zs;
  std::size_t clamped = 0;
  void build(float fx, float fy, float ppx, float ppy, int src_w, int src_h, double pitch_up_deg = 0.0) {
    const int H = contract::depth_h, W = contract::depth_w;
    const double ft = (W / 2.0) / std::tan(contract::depth_hfov_rad / 2.0);  // 目标焦距 (像素)
    const double d = pitch_up_deg * M_PI / 180.0, c = std::cos(d), s = std::sin(d);
    su.assign(H * W, -1);
    sv.assign(H * W, -1);
    zs.assign(H * W, 1.f);
    clamped = 0;
    for (int v = 0; v < H; ++v)
      for (int u = 0; u < W; ++u) {
        const double a = (u + 0.5 - W / 2.0) / ft, b = (v + 0.5 - H / 2.0) / ft;
        // 标称相机的射线 (a, b, 1) 在真机相机坐标系 (x 右, y 下, z 前) 里的方向
        const double xr = a, yr = b * c + s, zr = -b * s + c;
        const double us_f = ppx + fx * xr / zr, vs_f = ppy + fy * yr / zr;
        int us = int(std::lround(us_f)), vs = int(std::lround(vs_f));
        if (us < 1 || us >= src_w - 1 || vs < 1 || vs >= src_h - 1) {
          if (pitch_up_deg == 0.0) continue;
          us = std::min(std::max(us, 1), src_w - 2);
          vs = std::min(std::max(vs, 1), src_h - 2);
          ++clamped;
        }
        const int k = v * W + u;
        su[k] = us;
        sv[k] = vs;
        zs[k] = float((yr / zr) * s + c);  // 真机 z → 标称相机 z
      }
  }
  // raw: Z16, scale: 米/单位; out: 36x64 米, 0=无效
  std::size_t apply(const std::uint16_t* raw, int src_w, float scale, std::vector<float>& out) const {
    out.assign(contract::depth_dim, 0.f);
    std::size_t valid = 0;
    std::array<float, 9> buf{};
    for (int k = 0; k < contract::depth_dim; ++k) {
      if (su[k] < 0) continue;
      int n = 0;
      for (int dv = -1; dv <= 1; ++dv)
        for (int du = -1; du <= 1; ++du) {
          const std::uint16_t r = raw[(sv[k] + dv) * src_w + su[k] + du];
          if (r) buf[n++] = r * scale;
        }
      if (n < 3) continue;
      std::nth_element(buf.begin(), buf.begin() + n / 2, buf.begin() + n);
      out[k] = buf[n / 2] * zs[k];
      ++valid;
    }
    return valid;
  }
};

class Camera {
  struct Shared {
    std::mutex mutex;
    rs2::frame frame;
    double received = 0;
    std::size_t count = 0;
  };
  rs2::context context_;
  std::unique_ptr<rs2::pipeline> pipeline_;
  std::shared_ptr<Shared> latest_ = std::make_shared<Shared>();
  Remap remap_;
  int width_ = 0, height_ = 0;
  float scale_ = 0.001f;
  std::string serial_;
  std::thread watchdog_;
  std::atomic<bool> quit_{false};
  std::atomic<int> restarts_{0};
  std::atomic<bool> restarting_{false};

  rs2::pipeline_profile start_stream() {
    rs2::config config;
    config.enable_device(serial_);
    config.enable_stream(RS2_STREAM_DEPTH, 480, 270, RS2_FORMAT_Z16, 60);
    auto shared = latest_;
    pipeline_ = std::make_unique<rs2::pipeline>(context_);
    return pipeline_->start(config, [shared](rs2::frame frame) {
      const auto frames = frame.as<rs2::frameset>();
      if (!frames) return;
      const auto depth = frames.get_depth_frame();
      if (!depth) return;
      std::lock_guard<std::mutex> lock(shared->mutex);
      shared->frame = depth;
      shared->received = now();
      ++shared->count;
    });
  }
  void stop_stream() {  // 析构时用: 同步停止
    if (!pipeline_) return;
    try {
      pipeline_->stop();
    } catch (...) {
    }
    pipeline_.reset();
  }
  void abandon_stream() {  // 掉线时用: 失效的 pipeline 停止可能卡几秒, 放到后台线程里停, 不等它
    if (!pipeline_) return;
    std::shared_ptr<rs2::pipeline> old(pipeline_.release());
    std::thread([old] {
      try {
        old->stop();
      } catch (...) {
      }
    }).detach();
  }
  bool device_present() {
    try {
      for (auto&& d : context_.query_devices())
        if (std::string(d.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)) == serial_) return true;
    } catch (...) {
    }
    return false;
  }
  // 看门狗: 深度流停了 (USB 掉线/复位) → 重启 pipeline; 不行就硬件复位相机再重启
  void watch() {
    while (!quit_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      if (age() < 0.25) continue;
      restarting_ = true;
      abandon_stream();
      bool ok = false;
      const double t_begin = now();
      // 先反复尝试直接重开 (相机掉线后通常 1s 内重新枚举), 3s 不行再硬件复位
      while (!quit_ && !ok) {
        try {
          if (device_present()) {
            start_stream();
            const double t0 = now();
            while (!quit_ && now() - t0 < 1.5 && age() > 0.1) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            ok = age() < 0.1;
            if (!ok) abandon_stream();
          }
        } catch (...) {
          abandon_stream();
        }
        if (ok) break;
        if (now() - t_begin > 3.0) {
          try {
            for (auto&& d : context_.query_devices())
              if (std::string(d.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)) == serial_) d.hardware_reset();
          } catch (...) {
          }
          const double t0 = now();
          std::this_thread::sleep_for(std::chrono::seconds(2));
          while (!quit_ && now() - t0 < 10 && !device_present()) std::this_thread::sleep_for(std::chrono::milliseconds(200));
          if (now() - t_begin > 20.0) break;  // 交给外层下一轮
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
      }
      ++restarts_;
      restarting_ = false;
    }
  }

 public:
  explicit Camera(const std::string& audit_path, double pitch_up_deg = 0.0) {
    const auto devices = context_.query_devices();
    if (devices.size() != 1) throw std::runtime_error("expected exactly one D435i");
    const std::string name = devices[0].get_info(RS2_CAMERA_INFO_NAME);
    serial_ = devices[0].get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
    // 可选: 设置环境变量 G1_D435_SERIAL=<序列号>, 只接受这台相机 (防止接错相机)
    if (const char* want = std::getenv("G1_D435_SERIAL"); want && *want && serial_ != want)
      throw std::runtime_error("unexpected depth camera serial " + serial_);
    // 上一个进程没正常关闭相机时, 打开会报 "failed to set power state" → 硬件复位后重试
    rs2::pipeline_profile profile;
    for (int attempt = 0;; ++attempt) {
      try {
        profile = start_stream();
        break;
      } catch (const rs2::error& e) {
        pipeline_.reset();
        if (attempt >= 2) throw;
        try {
          for (auto&& d : context_.query_devices())
            if (std::string(d.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)) == serial_) d.hardware_reset();
        } catch (...) {
        }
        const double t0 = now();
        std::this_thread::sleep_for(std::chrono::seconds(3));
        while (now() - t0 < 12 && !device_present()) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        std::this_thread::sleep_for(std::chrono::seconds(1));
      }
    }
    const auto stream = profile.get_stream(RS2_STREAM_DEPTH).as<rs2::video_stream_profile>();
    const auto in = stream.get_intrinsics();
    width_ = in.width;
    height_ = in.height;
    scale_ = profile.get_device().first<rs2::depth_sensor>().get_depth_scale();
    remap_.build(in.fx, in.fy, in.ppx, in.ppy, width_, height_, pitch_up_deg);
    std::size_t inside = 0;
    for (int s : remap_.su) inside += s >= 0;
    const double src_hfov = 2 * std::atan(width_ / 2.0 / in.fx) * 180 / M_PI;
    const double src_vfov = 2 * std::atan(height_ / 2.0 / in.fy) * 180 / M_PI;
    std::ofstream audit(audit_path);
    audit << std::setprecision(10) << "{\"name\":" << std::quoted(name) << ",\"serial\":" << std::quoted(serial_)
          << ",\"width\":" << width_ << ",\"height\":" << height_ << ",\"fx\":" << in.fx << ",\"fy\":" << in.fy
          << ",\"ppx\":" << in.ppx << ",\"ppy\":" << in.ppy << ",\"distortion_model\":" << int(in.model)
          << ",\"depth_scale_m\":" << scale_ << ",\"src_hfov_deg\":" << src_hfov << ",\"src_vfov_deg\":" << src_vfov
          << ",\"target\":\"36x64 pinhole hfov87 square pixels\",\"target_pixels_inside_src\":" << inside
          << ",\"pitch_up_comp_deg\":" << pitch_up_deg << ",\"edge_clamped_pixels\":" << remap_.clamped << "}\n";
    if (inside != std::size_t(contract::depth_dim) || remap_.clamped > std::size_t(contract::depth_dim) / 10)
      throw std::runtime_error("D435 field of view does not cover the training camera (" + std::to_string(inside) + "/" + std::to_string(contract::depth_dim) + ")");
    watchdog_ = std::thread([this] { watch(); });
  }
  ~Camera() {
    quit_ = true;
    if (watchdog_.joinable()) watchdog_.join();
    stop_stream();
  }
  double age() const {
    std::lock_guard<std::mutex> lock(latest_->mutex);
    return latest_->received ? now() - latest_->received : 1e9;
  }
  std::size_t frames() const {
    std::lock_guard<std::mutex> lock(latest_->mutex);
    return latest_->count;
  }
  int restarts() const { return restarts_; }
  // 测试用: 通过本进程持有的句柄让相机硬件复位 (USB 断开再接入), 模拟掉线
  void debug_hardware_reset() {
    if (pipeline_) pipeline_->get_active_profile().get_device().hardware_reset();
  }
  bool restarting() const { return restarting_; }
  // 取最新一帧并重采样; 返回有效像素数 (没有帧返回 0); stamp = 收到该帧的时间
  std::size_t sample(std::vector<float>& out, double& stamp) {
    rs2::depth_frame frame{rs2::frame{}};
    {
      std::lock_guard<std::mutex> lock(latest_->mutex);
      frame = latest_->frame;
      stamp = latest_->received;
    }
    if (!frame) return 0;
    return remap_.apply(static_cast<const std::uint16_t*>(frame.get_data()), width_, scale_, out);
  }
};

}  // namespace d435
