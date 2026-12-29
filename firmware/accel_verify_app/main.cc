// On-device check of the LIFEnsembleAccel kernel, software backend and hardware (accelerator core) backend.
//
// For every fused network in fused_cases.h (the converter's real .tflite with fuse_ensembles=True, plus the input and
// output Nengo produced for it): replay the input one Invoke() per timestep through
//   * the software kernel (plain C++ on the MicroBlaze), and
//   * the hardware kernel (the same TFLM op, but the arithmetic runs in the LIF accelerator core over AXI-Lite),
// compare each against Nengo and against each other, and time both. A network too big for the core (more neurons or
// dimensions than it was built for) runs on the software backend only; the hardware kernel must refuse it.
//
// Like verify_app, every output is also dumped over the UART as raw float32 bit patterns so the comparison can be redone
// on a PC. Dump label: <case>/sw or <case>/hw.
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

#include "accel_bus.h"
#include "lif_accel_regs.h"
#include "snn_kernels.h"
// -DSNN_SWEEP runs the size sweep (sweep_cases.h: many ensemble sizes up to the core's capacity) instead of the three
// regression networks of fused_cases.h
#ifdef SNN_SWEEP
#include "sweep_cases.h"
#define kFusedCases kSweepCases
#define kNumFusedCases kNumSweepCases
#else
#include "fused_cases.h"
#endif

static void print_float(const char* label, float value) {
  const char* sign = value < 0.0f ? "-" : "";
  const float mag = fabsf(value);
  const int whole = (int)mag;
  const int frac = (int)((mag - (float)whole) * 1000000.0f);
  xil_printf("%s%s%d.%06d\n\r", label, sign, whole, frac);
}

alignas(16) static uint8_t tensor_arena[16 * 1024];
static uint32_t out_bits[2][8192];   // [0] software, [1] hardware (the sweep has 40 steps x 128 outputs = 5120 values)

static uint32_t FloatBits(float f) {
  uint32_t bits;
  memcpy(&bits, &f, sizeof(bits));
  return bits;
}

static void DumpCase(const DeviceCase& c, const char* tag, const uint32_t* bits) {
  xil_printf("DUMP_BEGIN %s/%s %d %d %d\n\r", c.name, tag, c.steps, c.in_dims, c.out_dims);
  for (int step = 0; step < c.steps; ++step) {
    xil_printf("S %d", step);
    for (int d = 0; d < c.in_dims; ++d) xil_printf(" %x", FloatBits(c.input[step * c.in_dims + d]));
    for (int d = 0; d < c.out_dims; ++d) xil_printf(" %x", bits[step * c.out_dims + d]);
    print("\n\r");
  }
  xil_printf("DUMP_END %s/%s\n\r", c.name, tag);
}

// One backend over one case. Returns true if every output is within the case's tolerance.
static bool RunBackend(const DeviceCase& c, bool hardware, uint32_t* bits) {
  xil_printf("\n\r--- %s backend ---\n\r", hardware ? "hardware (accelerator core)" : "software (MicroBlaze)");
  tflite::MicroErrorReporter micro_error_reporter;
  const tflite::Model* model = tflite::GetModel(c.model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    print("model schema version mismatch\n\r");
    return false;
  }
  tflite::MicroMutableOpResolver<1> resolver;
  resolver.AddCustom("LIFEnsembleAccel", hardware ? tflite::ops::micro::Register_LIFEnsembleAccel()
                                                  : tflite::ops::micro::Register_LIFEnsembleSoftware());
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena), &micro_error_reporter);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    print("AllocateTensors() failed (see the error above)\n\r");
    return false;
  }
  xil_printf("arena used: %d of %d bytes\n\r", (int)interpreter.arena_used_bytes(), (int)sizeof(tensor_arena));
  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  if (input->type != kTfLiteFloat32 || input->bytes != c.in_dims * sizeof(float) || output->type != kTfLiteFloat32 ||
      output->bytes != c.out_dims * sizeof(float)) {
    print("unexpected model input/output tensor\n\r");
    return false;
  }
  if (c.steps * c.out_dims > (int)(sizeof(out_bits[0]) / sizeof(out_bits[0][0]))) {
    print("out_bits is too small for this case\n\r");
    return false;
  }

  // Only the replay is timed: feed the input, Invoke, keep the output. The comparison with Nengo comes after the timer
  // stops, because its soft-float arithmetic is the test's work, not the kernel's.
  timer_rst();
  timer_start(NET);
  for (int step = 0; step < c.steps; ++step) {
    for (int d = 0; d < c.in_dims; ++d) input->data.f[d] = c.input[step * c.in_dims + d];
    if (interpreter.Invoke() != kTfLiteOk) {
      print("Invoke() failed\n\r");
      return false;
    }
    for (int d = 0; d < c.out_dims; ++d) bits[step * c.out_dims + d] = FloatBits(output->data.f[d]);
  }
  timer_stop(NET);

  float max_err = 0.0f;
  int bad = 0, first_bad = -1;
  for (int step = 0; step < c.steps; ++step) {
    for (int d = 0; d < c.out_dims; ++d) {
      float got;
      memcpy(&got, &bits[step * c.out_dims + d], sizeof(got));
      const float err = fabsf(got - c.expected[step * c.out_dims + d]);
      if (!(err <= c.tolerance)) {   // written so that a NaN output counts as bad
        ++bad;
        if (first_bad < 0) first_bad = step;
      }
      if (err > max_err || err != err) max_err = err;
    }
  }

  xil_printf("values compared:  %d (%d steps x %d outputs)\n\r", c.steps * c.out_dims, c.steps, c.out_dims);
  print_float("max |device - nengo| = ", max_err);
  print_float("tolerance           = ", c.tolerance);
  xil_printf("values over tolerance: %d (first at step %d)\n\r", bad, first_bad);
  print("replay time (the total is in ticks of 10.24 us):\n\r");
  timer_report(NET);
  print(bad == 0 ? "backend result: PASS\n\r" : "backend result: FAIL\n\r");
  return bad == 0;
}

#ifdef SNN_CORE_TIMING
// Where the time of one hardware step goes. Called right after the hardware backend of a case, while the core still holds
// that ensemble. Each piece of the kernel's Invoke() is repeated on its own, with the same register accesses, and the
// whole run of repetitions is timed (one timer tick is 10.24 us, too coarse for a single call).
static void BeginPiece(const char* name, int reps) {
  xil_printf("TIMING %s %d\n\r", name, reps);
  timer_rst();
  timer_start(NET);
}

static void EndPiece() {
  timer_stop(NET);
  timer_report(NET);
}

// start, then poll until done, as InvokeHardware does; adds the number of polls to *polls
static bool StartAndWait(uint32_t* polls) {
  SnnBusWrite(ACCEL_ADDR_AP_CTRL, 1);
  uint32_t n = 1;
  while (!(SnnBusRead(ACCEL_ADDR_AP_CTRL) & 2)) {
    if (++n > 10000000u) return false;
  }
  *polls += n;
  return true;
}

static bool TimeCore(const DeviceCase& c) {
  const int kReps = 1000, kReloadReps = 100;
  static volatile uint32_t sink;
  uint32_t polls = 0, reload_polls = 0;
  bool ok = true;
  print("\n\r--- core timing ---\n\r");

  // the core's own time: weights already inside (reload = 0)
  SnnBusWrite(ACCEL_ADDR_RELOAD_DATA, 0);
  BeginPiece("start_done", kReps);
  for (int i = 0; i < kReps && ok; ++i) ok = StartAndWait(&polls);
  EndPiece();

  // the same with the weights read from DDR again on every start
  SnnBusWrite(ACCEL_ADDR_RELOAD_DATA, 1);
  BeginPiece("reload_start_done", kReloadReps);
  for (int i = 0; i < kReloadReps && ok; ++i) ok = StartAndWait(&reload_polls);
  EndPiece();
  SnnBusWrite(ACCEL_ADDR_RELOAD_DATA, 0);

  BeginPiece("write_x", kReps);
  for (int i = 0; i < kReps; ++i)
    for (int k = 0; k < c.in_dims; ++k) SnnBusWrite(ACCEL_ADDR_INPUT_VEC_BASE + 4 * k, FloatBits(c.input[k]));
  EndPiece();

  BeginPiece("read_y", kReps);
  for (int i = 0; i < kReps; ++i)
    for (int k = 0; k < c.out_dims; ++k) sink = SnnBusRead(ACCEL_ADDR_FILTERED_VEC_BASE + 4 * k);
  EndPiece();

  xil_printf("POLLS start_done %u reload_start_done %u\n\r", (unsigned)polls, (unsigned)reload_polls);
  if (!ok) print("core timing: the core never finished\n\r");
  return ok;
}
#endif

int main(int argc, char** argv) {
  init_platform();
  print("\n\n\n\nLIFEnsembleAccel on the board: software vs accelerator core vs Nengo\n\r");
#ifdef SNN_CACHES_ON
  // Timing with the instruction and data caches on (init_platform enables them). The core reads the weights straight
  // from DDR: they are constants the program never writes, so no cache line is newer than DDR; flush anyway.
  Xil_DCacheFlush();
  print("caches: ON\n\r");
#else
  Xil_DCacheDisable();   // the core reads the weights straight from DDR: no cache may hold newer data than DDR
  Xil_ICacheDisable();
  print("caches: OFF\n\r");
#endif

  // sanity: the core is where the design says it is and idle
  xil_printf("AP_CTRL of the core: 0x%x (bit 2 = idle)\n\r", (unsigned)SnnBusRead(ACCEL_ADDR_AP_CTRL));

  int failed = 0, runs = 0;
  for (int i = 0; i < kNumFusedCases; ++i) {
    const DeviceCase& c = kFusedCases[i];
    xil_printf("\n\r=== %s: %d neurons, %d-D, %d steps ===\n\r", c.name, c.neurons, c.in_dims, c.steps);
    ++runs;
    const bool sw_ok = RunBackend(c, false, out_bits[0]);
    DumpCase(c, "sw", out_bits[0]);
    bool ok = sw_ok;
    if (c.neurons <= ACCEL_DEPTH_SPIKES_OUT && c.in_dims <= ACCEL_DEPTH_INPUT_VEC) {
      const bool hw_ok = RunBackend(c, true, out_bits[1]);
      DumpCase(c, "hw", out_bits[1]);
      ok = ok && hw_ok;
#ifdef SNN_CORE_TIMING
      if (hw_ok && !TimeCore(c)) ok = false;
#endif
      if (sw_ok && hw_ok) {
        float worst = 0.0f;
        for (int k = 0; k < c.steps * c.out_dims; ++k) {
          uint32_t a = out_bits[0][k], b = out_bits[1][k];
          float fa, fb;
          memcpy(&fa, &a, 4);
          memcpy(&fb, &b, 4);
          const float e = fabsf(fa - fb);
          if (!(e <= worst)) worst = e;
        }
        print_float("max |hardware - software| = ", worst);
        if (!(worst <= c.tolerance)) ok = false;
      }
    } else {
      xil_printf("\n\r(%d neurons or %d dims are more than the core holds, %d x %d: software backend only)\n\r",
                 c.neurons, c.in_dims, ACCEL_DEPTH_SPIKES_OUT, ACCEL_DEPTH_INPUT_VEC);
    }
    xil_printf("case result: %s\n\r", ok ? "PASS" : "FAIL");
    if (!ok) ++failed;
  }

  xil_printf("\n\r%d of %d networks passed\n\r", runs - failed, runs);
  print(failed == 0 ? "RESULT: PASS\n\r" : "RESULT: FAIL\n\r");
  Xil_DCacheDisable();
  Xil_ICacheDisable();
  cleanup_platform();
  return failed == 0 ? 0 : -1;
}
