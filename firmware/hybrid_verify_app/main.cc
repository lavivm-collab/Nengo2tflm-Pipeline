// On-device check of hybrid networks (TensorFlow layers + spiking ensembles) in TFLM on the MicroBlaze.
//
// For every network in hybrid_cases.h (src/make_hybrid_reference_data.py --board): replay the input one Invoke() per
// timestep and compare with NengoDL's simulation of the same network
//   * the unfused model (software): every ensemble's spikes and the output
//   * the fused model, software kernel
//   * the fused model with the ensemble on the accelerator core, where the core can take it (exactly one fused
//     ensemble of at most 32 neurons): must be bit-identical to the software kernel
// The ordinary layers always run in software (float32).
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
#include "hybrid_cases.h"

#define MAX_VALUES 2048          // steps x outputs of one case
#define CORE_NEURONS 32

static const float kOutTol = 1e-4f;
alignas(16) static uint8_t tensor_arena[64 * 1024];
static float outputs[2][MAX_VALUES];      // [0] fused software, [1] fused on the core
static int failures = 0;

static void print_small(const char* label, float value) {   // value * 1e6, xil_printf has no floats
  xil_printf("%s%d e-6\n\r", label, (int)(value * 1000000.0f + 0.5f));
}

// which: 0 = unfused, 1 = fused software, 2 = fused accelerator
static bool Replay(const HybridCase& c, int which, float* keep) {
  tflite::MicroMutableOpResolver<20> resolver;
  resolver.AddCustom("LIFSpikeLayer", tflite::ops::micro::Register_LIFSpikeLayer());
  resolver.AddCustom("HardwareSynapseLayer", tflite::ops::micro::Register_HardwareSynapseLayer());
  resolver.AddCustom("LIFEnsembleAccel", which == 2 ? tflite::ops::micro::Register_LIFEnsembleAccel()
                                                    : tflite::ops::micro::Register_LIFEnsembleSoftware());
  AddBuiltins(resolver);

  tflite::MicroAllocator* allocator = tflite::MicroAllocator::Create(tensor_arena, sizeof(tensor_arena));
  tflite::MicroResourceVariables* variables = tflite::MicroResourceVariables::Create(allocator, 8);
  tflite::MicroInterpreter interp(tflite::GetModel(which == 0 ? c.model : c.fused), resolver, allocator, variables);
  if (interp.AllocateTensors() != kTfLiteOk) return false;

  TfLiteTensor* y = nullptr;
  TfLiteTensor* s[2] = {nullptr, nullptr};
  for (size_t i = 0; i < interp.outputs_size(); ++i) {
    TfLiteTensor* t = interp.output(i);
    const int size = (int)(t->bytes / sizeof(float));
    if (size == c.outputs) y = t;
    for (int e = 0; e < c.n_ens; ++e)
      if (size == c.n[e]) s[e] = t;
  }
  if (!y) return false;

  const int total_n = c.n[0] + c.n[1];
  int mismatches = 0;
  float err = 0.0f;
  timer_rst();
  timer_start(NET);
  for (int k = 0; k < c.steps; ++k) {
    memcpy(interp.input(0)->data.f, c.in + k * c.inputs, c.inputs * sizeof(float));
    if (interp.Invoke() != kTfLiteOk) return false;
    if (which == 0) {
      int at = k * total_n;
      for (int e = 0; e < c.n_ens; ++e)
        for (int i = 0; i < c.n[e]; ++i, ++at)
          mismatches += (s[e]->data.f[i] > 0.0f) != (c.spikes[at] > 0.0f);
    }
    for (int d = 0; d < c.outputs; ++d) {
      const float e = fabsf(y->data.f[d] - c.out[k * c.outputs + d]);
      if (!(e <= err)) err = e;
      if (keep) keep[k * c.outputs + d] = y->data.f[d];
    }
  }
  timer_stop(NET);
  if (which == 0) xil_printf("  spike mismatches vs NengoDL: %d\n\r", mismatches);
  print_small("  max |output - NengoDL|: ", err);
  xil_printf("  arena %d B; replay time for %d steps (ticks of 10.24 us):", (int)interp.arena_used_bytes(), c.steps);
  timer_report(NET);
  if (mismatches != 0 || !(err <= kOutTol)) {
    ++failures;
    xil_printf("  CHECK FAILED\n\r");
  }
  return true;
}

static void Fail(const char* what) {
  ++failures;
  xil_printf("  FAILED to run: %s\n\r", what);
}

static void RunAll(const char* caches) {
  xil_printf("\n\r########## CACHES %s\n\r", caches);
  for (int i = 0; i < kNumHybridCases; ++i) {
    const HybridCase& c = kHybridCases[i];
    xil_printf("\n\r=== %s: %d steps, %d inputs, %d outputs\n\r", c.name, c.steps, c.inputs, c.outputs);
    if (c.steps * c.outputs > MAX_VALUES) { Fail("case too large for the output buffer"); continue; }
    xil_printf(" unfused model\n\r");
    if (!Replay(c, 0, nullptr)) Fail("unfused");
    xil_printf(" fused model, software kernel\n\r");
    const bool sw = Replay(c, 1, outputs[0]);
    if (!sw) Fail("fused software");
    xil_printf(" fused model, accelerator core\n\r");
    if (c.n_fused != 1 || c.core_n > CORE_NEURONS) {
      xil_printf("  skipped: %d fused ensembles (the core takes one, of at most %d neurons)\n\r", c.n_fused, CORE_NEURONS);
    } else if (!Replay(c, 2, outputs[1])) {
      Fail("accelerator");
    } else if (sw) {
      const bool same = memcmp(outputs[0], outputs[1], c.steps * c.outputs * sizeof(float)) == 0;
      failures += !same;
      xil_printf("  accelerator vs software output: %s\n\r", same ? "bit-identical" : "DIFFERENT");
    }
  }
}

int main() {
  init_platform();      // leaves the instruction and data caches ON
  xil_printf("\n\rHybrid networks on the MicroBlaze\n\r");
  // The core reads the weights straight from DDR. They are constants the program never writes; flush anyway.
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
