// 对 D435i 发硬件复位 (相机会断开并重新接入 USB, 使 usbcore quirks 等设置生效)。不需要 root。
#include <librealsense2/rs.hpp>
#include <iostream>
int main() {
  try {
    rs2::context ctx;
    auto devs = ctx.query_devices();
    if (devs.size() != 1) throw std::runtime_error("expected one D435i");
    std::cout << "RESET serial=" << devs[0].get_info(RS2_CAMERA_INFO_SERIAL_NUMBER) << std::endl;
    devs[0].hardware_reset();
    std::cout << "CAMERA_RESET_REQUESTED" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "CAMERA_RESET_FAIL " << e.what() << std::endl;
    return 1;
  }
}
