cmake_minimum_required(VERSION 3.16)
project(echo_orb_runner LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT ORB_SOURCE)
  message(FATAL_ERROR "Set ORB_SOURCE to the pinned, patched ORB-SLAM3 tree")
endif()
find_package(OpenCV 4 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Pangolin REQUIRED)
# echo_orb_runner replays a recorded episode (run_slam.py); echo_live_runner tracks frames streamed on stdin
# (slam/live/live_slam.py). Both share echo_observer.h.
foreach(runner echo_orb_runner echo_live_runner)
  if(runner STREQUAL "echo_orb_runner")
    add_executable(${runner} runner.cc)
  else()
    add_executable(${runner} live_runner.cc)
  endif()
  # Match upstream's Eigen/Sophus SIMD alignment and struct layout. Mixing
  # -march=native library headers with a baseline-ISA caller corrupts Frame data.
  target_compile_options(${runner} PRIVATE -march=native)
  target_include_directories(${runner} PRIVATE
    ${ORB_SOURCE} ${ORB_SOURCE}/include ${ORB_SOURCE}/include/CameraModels
    ${ORB_SOURCE}/Thirdparty/Sophus ${EIGEN3_INCLUDE_DIR} ${Pangolin_INCLUDE_DIRS})
  target_link_libraries(${runner} PRIVATE ${OpenCV_LIBS} ${Pangolin_LIBRARIES}
    ${ORB_SOURCE}/lib/libORB_SLAM3.so
    ${ORB_SOURCE}/Thirdparty/DBoW2/lib/libDBoW2.so
    ${ORB_SOURCE}/Thirdparty/g2o/lib/libg2o.so boost_serialization crypto)
  # Pangolin's isolated install has transitive shared libraries with no own rpath.
  # Use a transitive executable RPATH so running does not depend on shell state.
  target_link_options(${runner} PRIVATE "-Wl,--disable-new-dtags")
endforeach()
