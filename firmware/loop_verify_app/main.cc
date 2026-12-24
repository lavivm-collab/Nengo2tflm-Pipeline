// On-device check of networks with loops (recurrent connections) in TFLM on the MicroBlaze.
//
// For every network in loop_cases.h (src/make_loop_reference_data.py --board-steps N): replay Nengo's input one
// Invoke() per timestep through the converted model, whose loop values live in TFLM resource variables, and compare
// every ensemble's spikes and the output with Nengo. Then the fused model with the software kernel, and, where the
// accelerator can take it (exactly one fused ensemble), with the core, which must be bit-identical to software.
//
// NOT YET RUN ON THE BOARD.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "platform.h"
#include "xil_cache.h"
#include "xil_printf.h"

#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_resource_variable.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "timer.h"

#include "accel_bus.h"
#include "lif_accel_regs.h"
#include "snn_kernels.h"
#include "loop_cases.h"

#define MAX_BOARD_STEPS 1000
#define MAX_BOARD_DIMS 8

alignas(16) static uint8_t tensor_arena[32 * 1024];
static float outputs[2][MAX_BOARD_STEPS * MAX_BOARD_DIMS];   // [0] software fused, [1] accelerator fused

// Same criteria as firmware/host_test/loop_host_test.cc over the few steps run here: every spike equal to Nengo's, the
// output within 0.1, and the core bit-identical to the software kernel.
static int failures = 0;

static void print_float(const char* label, float value) {
  const char* sign = value < 0.0f ? "-" : "";
  const float mag = fabsf(value);
  const int whole = (int)mag;
  const int frac = (int)((mag - (float)whole) * 1000000.0f);
  xil_printf("%s%s%d.%06d\n\r", label, sign, whole, frac);
}

// which: 0 = unfused, 1 = fused software, 2 = fused accelerator. Returns false if the model cannot run that way.
static bool Replay(const LoopCase& c, int which, float* keep) {
  tflite::MicroMutableOpResolver<10> resolver;
  resolver.AddFullyConnected();
  resolver.AddCustom("LIFSpikeLayer", tflite::ops::micro::Register_LIFSpikeLayer());
  resolver.AddCustom("HardwareSynapseLayer", tflite::ops::micro::Register_HardwareSynapseLayer());
  resolver.AddCustom("LIFEnsembleAccel", which == 2 ? tflite::ops::micro::Register_LIFEnsembleAccel()
                                                    : tflite::ops::micro::Register_LIFEnsembleSoftware());
  resolver.AddAdd();
  resolver.AddMul();
  resolver.AddCallOnce();
  resolver.AddVarHandle();
  resolver.AddReadVariable();
  resolver.AddAssignVariable();

  tflite::MicroAllocator* allocator = tflite::MicroAllocator::Create(tensor_arena, sizeof(tensor_arena));
  tflite::MicroResourceVariables* variables = tflite::MicroResourceVariables::Create(allocator, 8);
  tflite::MicroInterpreter interp(tflite::GetModel(which == 0 ? c.model : c.fused), resolver, allocator, variables);
  if (interp.AllocateTensors() != kTfLiteOk) return false;

  TfLiteTensor* y = nullptr;
  TfLiteTensor* s[3] = {nullptr, nullptr, nullptr};
  for (size_t i = 0; i < interp.outputs_size(); ++i) {
    TfLiteTensor* t = interp.output(i);
    const int size = (int)(t->bytes / sizeof(float));
    if (size == c.dims) y = t;
    for (int e = 0; e < c.n_ens; ++e)
      if (size == c.n[e]) s[e] = t;
  }
  if (!y) return false;

  int total_n = 0;
  for (int e = 0; e < c.n_ens; ++e) total_n += c.n[e];
  long mismatches = 0;
  int first = -1;
  float err = 0.0f;
  timer_rst();
  timer_start(NET);
  for (int k = 0; k < c.steps; ++k) {
    memcpy(interp.input(0)->data.f, c.in + k * c.dims, c.dims * sizeof(float));
    const TfLiteStatus status = interp.Invoke();
    if (status != kTfLiteOk) return false;
    if (which == 0) {
      int at = k * total_n;
      for (int e = 0; e < c.n_ens; ++e)
        for (int i = 0; i < c.n[e]; ++i, ++at)
          if ((s[e]->data.f[i] > 0.0f) != (c.spikes[at] > 0.0f)) {
            ++mismatches;
            if (first < 0) first = k;
          }
    }
    for (int d = 0; d < c.dims; ++d) {
      const float e = fabsf(y->data.f[d] - c.out[k * c.dims + d]);
      if (e > err) err = e;
      if (keep) keep[k * c.dims + d] = y->data.f[d];
    }
  }
  timer_stop(NET);
  if (which == 0) xil_printf("  spike mismatches vs Nengo: %d (first at step %d)\n\r", (int)mismatches, first);
  print_float("  max |output - Nengo|: ", err);
  xil_printf("  replay time for %d steps (ticks of 10.24 us, the 24-bit counter wraps at 172 s):", c.steps);
  timer_report(NET);
  if (mismatches != 0 || !(err <= 0.1f)) {
    ++failures;
    xil_printf("  CHECK FAILED\n\r");
  }
  return true;
}

static void RunAll(const char* caches) {
  xil_printf("\n\r########## CACHES %s\n\r", caches);
  for (int i = 0; i < kNumLoopCases; ++i) {
    const LoopCase& c = kLoopCases[i];
    xil_printf("\n\r=== %s: %d steps, %d-D\n\r", c.name, c.steps, c.dims);
    xil_printf(" unfused model\n\r");
    if (!Replay(c, 0, nullptr)) {
      ++failures;
      xil_printf("  FAILED to run\n\r");
    }
    xil_printf(" fused model, software kernel\n\r");
    const bool sw = Replay(c, 1, outputs[0]);
    if (!sw) {
      ++failures;
      xil_printf("  FAILED to run\n\r");
    }
    xil_printf(" fused model, accelerator core\n\r");
    if (c.n_fused != 1) {
      xil_printf("  skipped: %d fused ensembles, the core takes exactly one\n\r", c.n_fused);
    } else if (!Replay(c, 2, outputs[1])) {
      ++failures;
      xil_printf("  FAILED to run\n\r");
    } else if (sw) {
      const bool same = memcmp(outputs[0], outputs[1], c.steps * c.dims * sizeof(float)) == 0;
      failures += !same;
      xil_printf("  accelerator vs software output: %s\n\r", same ? "bit-identical" : "DIFFERENT");
    }
  }
}

int main() {
  init_platform();      // leaves the instruction and data caches ON
  xil_printf("\n\rLoop networks on the MicroBlaze (TFLM resource variables)\n\r");
  // The core reads the weights straight from DDR. They are constants the program never writes, so no cache line can be
  // newer than DDR; flush anyway before the core is used.
  Xil_DCacheFlush();
  RunAll("ON");
  // as firmware/accel_verify_app: the configuration the earlier board measurements were made in
  Xil_DCacheDisable();
  Xil_ICacheDisable();
  RunAll("OFF");
  xil_printf("\n\rRESULT: %s (%d failed checks)\n\r", failures == 0 ? "PASS" : "FAIL", failures);
  cleanup_platform();
  return 0;
}
