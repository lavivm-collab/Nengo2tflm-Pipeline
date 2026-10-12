// Host stand-in for the board's hardware timer API (timer_files/timer.h): the instrumented TFLM kernels call these,
// and on a computer they have nothing to time.
#pragma once
enum layer { NET = 0, FC = 1, CONV2D = 2, MAXPOOL = 3, SOFTMAX = 4, DEPTHCONV = 5, LSTM = 6 };
inline void timer_rst() {}
inline void timer_start(int) {}
inline void timer_stop(int) {}
inline void timer_report(int) {}
