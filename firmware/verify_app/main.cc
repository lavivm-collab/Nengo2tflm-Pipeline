// On-device check that the TFLM custom ops reproduce Nengo.
//
// For every network in device_cases.h: load the converter's real .tflite, replay the input Nengo's
// input node produced (one value set per Invoke(), i.e. per simulation timestep), and compare every
// output against what Nengo's output node produced for it. The model, the input and the expected
// output all come from one Nengo run: src/make_reference_data.py.
//
// The device checks itself (PASS/FAIL below) and ALSO dumps every output it computed over the UART,
// so the comparison can be redone independently on a PC: docs/uart_dump_vs_nengo.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "platform.h"
#include "xil_cache.h"
#include "xil_printf.h"

#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "timer.h"

#include "snn_kernels.h"
#include "device_cases.h"

// xil_printf has no floating point support, so split the value into sign, whole and fraction.
static void print_float(const char* label, float value) {
  const char* sign = value < 0.0f ? "-" : "";
  const float mag = fabsf(value);
  const int whole = (int)mag;
  const int frac = (int)((mag - (float)whole) * 1000000.0f);
  xil_printf("%s%s%d.%06d\n\r", label, sign, whole, frac);
}

// Every model's tensors (and the persistent neuron/synapse state) live in here; each case starts
// a fresh interpreter on it, so the state of one network never leaks into the next.
alignas(16) static uint8_t tensor_arena[16 * 1024];

// The device's outputs are kept here during the (timed) replay and sent out afterwards, so the
// printing does not distort the timing. Raw float32 bit patterns, see DumpCase().
static uint32_t out_bits[4096];

static uint32_t FloatBits(float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  return bits;
}

// Sends everything the PC needs to do its own comparison against Nengo, one line per timestep:
//   S <step> <input bits...> <output bits...>
// Every float is its exact 32-bit pattern in hex (xil_printf cannot print floats, and a decimal
// print would round), so the PC recovers the very same numbers the device computed.
static void DumpCase(const DeviceCase& c) {
  xil_printf("DUMP_BEGIN %s %d %d %d\n\r", c.name, c.steps, c.in_dims, c.out_dims);
  for (int step = 0; step < c.steps; ++step) {
    xil_printf("S %d", step);
    for (int d = 0; d < c.in_dims; ++d) xil_printf(" %x", FloatBits(c.input[step * c.in_dims + d]));
    for (int d = 0; d < c.out_dims; ++d) xil_printf(" %x", out_bits[step * c.out_dims + d]);
    print("\n\r");
  }
  xil_printf("DUMP_END %s\n\r", c.name);
}

// Returns true if every output of the replay is within the case's tolerance.
static bool RunCase(const DeviceCase& c) {
  xil_printf("\n\r=== %s: %d neurons, %d-D, %d steps ===\n\r", c.name, c.neurons, c.in_dims,
             c.steps);

  tflite::MicroErrorReporter micro_error_reporter;
  tflite::ErrorReporter* error_reporter = &micro_error_reporter;

  const tflite::Model* model = tflite::GetModel(c.model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    print("model schema version mismatch\n\r");
    return false;
  }

  // FULLY_CONNECTED (x2), LIFSpikeLayer, HardwareSynapseLayer
  tflite::MicroMutableOpResolver<3> resolver;
  resolver.AddFullyConnected();
  resolver.AddCustom("LIFSpikeLayer", tflite::ops::micro::Register_LIFSpikeLayer());
  resolver.AddCustom("HardwareSynapseLayer", tflite::ops::micro::Register_HardwareSynapseLayer());

  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena),
                                       error_reporter);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    print("AllocateTensors() failed (see the error above)\n\r");
    return false;
  }
  xil_printf("arena used: %d of %d bytes\n\r", (int)interpreter.arena_used_bytes(),
             (int)sizeof(tensor_arena));

  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  if (input->type != kTfLiteFloat32 || input->bytes != c.in_dims * sizeof(float) ||
      output->type != kTfLiteFloat32 || output->bytes != c.out_dims * sizeof(float)) {
    print("unexpected model input/output tensor\n\r");
    return false;
  }

  if (c.steps * c.out_dims > (int)(sizeof(out_bits) / sizeof(out_bits[0]))) {
    print("out_bits is too small for this case\n\r");
    return false;
  }

  float max_err = 0.0f;
  int bad = 0;
  int first_bad = -1;
  timer_rst();
  timer_start(NET);
  for (int step = 0; step < c.steps; ++step) {
    for (int d = 0; d < c.in_dims; ++d) input->data.f[d] = c.input[step * c.in_dims + d];
    if (interpreter.Invoke() != kTfLiteOk) {
      print("Invoke() failed\n\r");
      return false;
    }
    for (int d = 0; d < c.out_dims; ++d) {
      const float got = output->data.f[d];
      const float want = c.expected[step * c.out_dims + d];
      out_bits[step * c.out_dims + d] = FloatBits(got);
      const float err = fabsf(got - want);
      // written so that a NaN output counts as bad
      if (!(err <= c.tolerance)) {
        ++bad;
        if (first_bad < 0) first_bad = step;
      }
      if (err > max_err || err != err) max_err = err;
    }
  }
  timer_stop(NET);

  xil_printf("\n\rvalues compared:  %d (%d steps x %d outputs)\n\r", c.steps * c.out_dims,
             c.steps, c.out_dims);
  print_float("max |device - nengo| = ", max_err);
  print_float("tolerance           = ", c.tolerance);
  xil_printf("values over tolerance: %d (first at step %d)\n\r", bad, first_bad);
  print("replay time (the total is in ticks of 10.24 us):\n\r");
  timer_report(NET);
  print(bad == 0 ? "case result: PASS\n\r" : "case result: FAIL\n\r");
  DumpCase(c);
  return bad == 0;
}

int main(int argc, char** argv) {
  init_platform();
  print("\n\n\n\nSNN kernel verification: TFLM custom ops vs Nengo\n\r");

  Xil_DCacheDisable();
  Xil_ICacheDisable();

  int failed = 0;
  for (int i = 0; i < kNumDeviceCases; ++i) {
    if (!RunCase(kDeviceCases[i])) ++failed;
  }

  xil_printf("\n\r%d of %d networks passed\n\r", kNumDeviceCases - failed, kNumDeviceCases);
  print(failed == 0 ? "RESULT: PASS\n\r" : "RESULT: FAIL\n\r");

  Xil_DCacheDisable();
  Xil_ICacheDisable();
  cleanup_platform();
  return failed == 0 ? 0 : -1;
}
