// On-device check that the TFLM custom ops reproduce Nengo.
//
// Loads the converter's real .tflite, replays the input Nengo's input node produced (one value
// per Invoke(), i.e. per simulation timestep), and compares every output against what Nengo's
// output node produced for it. All three come from one Nengo run: src/make_reference_data.py.
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "platform.h"
#include "xil_cache.h"
#include "xil_printf.h"

#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "timer.h"

#include "snn_kernels.h"
#include "two_neurons_ref_data.h"

// xil_printf has no floating point support, so split the value into sign, whole and fraction.
static void print_float(const char* label, float value) {
  const char* sign = value < 0.0f ? "-" : "";
  const float mag = fabsf(value);
  const int whole = (int)mag;
  const int frac = (int)((mag - (float)whole) * 1000000.0f);
  xil_printf("%s%s%d.%06d\n\r", label, sign, whole, frac);
}

static int Fail(const char* why) {
  xil_printf("%s\n\r", why);
  print("RESULT: FAIL\n\r");
  return -1;
}

int main(int argc, char** argv) {
  init_platform();
  print("\n\n\n\nSNN kernel verification: TFLM custom ops vs Nengo\n\r");

  Xil_DCacheDisable();
  Xil_ICacheDisable();
  timer_rst();

  tflite::MicroErrorReporter micro_error_reporter;
  tflite::ErrorReporter* error_reporter = &micro_error_reporter;

  const tflite::Model* model = tflite::GetModel(kModel);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    return Fail("model schema version mismatch");
  }

  // FULLY_CONNECTED (x2), LIFSpikeLayer, HardwareSynapseLayer
  tflite::MicroMutableOpResolver<3> resolver;
  resolver.AddFullyConnected();
  resolver.AddCustom("LIFSpikeLayer", tflite::ops::micro::Register_LIFSpikeLayer());
  resolver.AddCustom("HardwareSynapseLayer", tflite::ops::micro::Register_HardwareSynapseLayer());

  static uint8_t tensor_arena[8 * 1024];
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena),
                                       error_reporter);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    return Fail("AllocateTensors() failed (see the error above)");
  }
  xil_printf("arena used: %d of %d bytes\n\r", (int)interpreter.arena_used_bytes(),
             (int)sizeof(tensor_arena));

  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  if (input->type != kTfLiteFloat32 || input->bytes != sizeof(float) ||
      output->type != kTfLiteFloat32 || output->bytes != sizeof(float)) {
    return Fail("unexpected model input/output tensor (want one float32 each)");
  }

  float max_err = 0.0f;
  int bad = 0;
  int first_bad = -1;
  timer_start(NET);
  for (int step = 0; step < kNumSteps; ++step) {
    input->data.f[0] = kInput[step];
    if (interpreter.Invoke() != kTfLiteOk) {
      return Fail("Invoke() failed");
    }
    const float got = output->data.f[0];
    const float err = fabsf(got - kExpectedOut[step]);
    // written so that a NaN output counts as bad
    if (!(err <= kTolerance)) {
      ++bad;
      if (first_bad < 0) first_bad = step;
    }
    if (err > max_err || err != err) max_err = err;
    if (step < 5) {
      xil_printf("step %d:\n\r", step);
      print_float("  device = ", got);
      print_float("  nengo  = ", kExpectedOut[step]);
    }
  }
  timer_stop(NET);

  xil_printf("\n\rsteps compared:   %d\n\r", kNumSteps);
  print_float("max |device - nengo| = ", max_err);
  print_float("tolerance           = ", kTolerance);
  xil_printf("steps over tolerance: %d (first at step %d)\n\r", bad, first_bad);
  print("replay time (the total is in ticks of 10.24 us):\n\r");
  timer_report(NET);

  print(bad == 0 ? "RESULT: PASS\n\r" : "RESULT: FAIL\n\r");

  Xil_DCacheDisable();
  Xil_ICacheDisable();
  cleanup_platform();
  return bad == 0 ? 0 : -1;
}
