// Stand-in for lstm_accel/LSTMAccel.h in a design WITHOUT the LSTM accelerator (the LIF-accelerator design replaced it).
// The stock TFLM LSTM kernel (lstm_eval.cc) includes this header and, with HWFlag_LSTM 0, always takes its software
// path; the function below only has to exist so that the unused hardware branch compiles. The SNN models never use an
// LSTM, so nothing here ever runs.
#pragma once
#define HWFlag_LSTM 0

template <class... A>
inline void LstmAllStepsInteger8x8_16HW(A...) {}
