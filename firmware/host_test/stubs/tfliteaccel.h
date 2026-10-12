// Host stand-in for the board's tfliteaccel.h (the int8 FC/conv accelerator driver). Only the int8 path calls it, and
// the float32 SNN models never reach that path; with the flag 0 the stock reference kernel runs.
#pragma once
#define HWFlag_fullconn 0
template <class... A>
inline void tfliteAccelHW(A...) {}
