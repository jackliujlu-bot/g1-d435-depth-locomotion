cmake_minimum_required(VERSION 3.12)
project(g1_sB_depth LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(UNITREE_SDK2_ROOT "/home/unitree/g1_d435i_v2_20261012/thirdparty/sdk" CACHE PATH "SDK2 root")
set(ONNXRUNTIME_ROOT "/home/unitree/g1_d435i_v2_20261012/thirdparty/onnxruntime" CACHE PATH "ORT root")
set(RS_INCLUDE "/opt/ros/noetic/include" CACHE PATH "librealsense include")
set(RS_LIB "/opt/ros/noetic/lib/aarch64-linux-gnu/librealsense2.so" CACHE FILEPATH "librealsense lib")

add_executable(g1_sB_depth controller.cpp)
target_include_directories(g1_sB_depth PRIVATE "${CMAKE_SOURCE_DIR}"
  "${UNITREE_SDK2_ROOT}/include" "${ONNXRUNTIME_ROOT}/include"
  /usr/local/include/ddscxx /usr/local/include /usr/local/include/iceoryx/v2.0.2 "${RS_INCLUDE}")
target_link_libraries(g1_sB_depth
  "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so"
  "${UNITREE_SDK2_ROOT}/lib/aarch64/libunitree_sdk2.a"
  "${RS_LIB}" ddsc ddscxx rt pthread)
set_target_properties(g1_sB_depth PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib;/opt/ros/noetic/lib/aarch64-linux-gnu")

add_executable(replay_test tests/replay_test.cpp)
target_include_directories(replay_test PRIVATE "${CMAKE_SOURCE_DIR}" "${ONNXRUNTIME_ROOT}/include")
target_link_libraries(replay_test "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so" pthread)
set_target_properties(replay_test PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")

add_executable(remap_test tests/remap_test.cpp)
target_include_directories(remap_test PRIVATE "${CMAKE_SOURCE_DIR}" "${RS_INCLUDE}")
target_link_libraries(remap_test "${RS_LIB}")
set_target_properties(remap_test PROPERTIES BUILD_RPATH "/opt/ros/noetic/lib/aarch64-linux-gnu")

add_executable(camera_reset tests/camera_reset.cpp)
target_include_directories(camera_reset PRIVATE "${RS_INCLUDE}")
target_link_libraries(camera_reset "${RS_LIB}")
set_target_properties(camera_reset PROPERTIES BUILD_RPATH "/opt/ros/noetic/lib/aarch64-linux-gnu")

add_executable(camera_watch_test tests/camera_watch_test.cpp)
target_include_directories(camera_watch_test PRIVATE "${CMAKE_SOURCE_DIR}" "${RS_INCLUDE}")
target_link_libraries(camera_watch_test "${RS_LIB}" pthread)
set_target_properties(camera_watch_test PROPERTIES BUILD_RPATH "/opt/ros/noetic/lib/aarch64-linux-gnu")

add_executable(pitch_test tests/pitch_test.cpp)
target_include_directories(pitch_test PRIVATE "${CMAKE_SOURCE_DIR}" "${RS_INCLUDE}")
target_link_libraries(pitch_test "${RS_LIB}")
set_target_properties(pitch_test PROPERTIES BUILD_RPATH "/opt/ros/noetic/lib/aarch64-linux-gnu")
