// Stand-in for Vitis HLS's <hls_math.h>, ONLY for building the accelerator core with a plain g++ on a computer
// (firmware/host_test/accel_host_test.cc). The core calls hls::expf / expm1f / log1pf, which in a real HLS build become
// hardware cores; here they are the C library's. Never on the include path of an HLS or board build.
#pragma once
#include <cmath>

namespace hls {
inline float expf(float x) { return ::expf(x); }
inline float expm1f(float x) { return ::expm1f(x); }
inline float log1pf(float x) { return ::log1pf(x); }
}  // namespace hls
