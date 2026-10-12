// Bare-metal check of the LIF accelerator core, driven by the MicroBlaze on the Ultra96-V2.
//
// It plays the part of the C testbench (firmware/accel/lif_accel_tb.cpp) against the REAL hardware: same Nengo
// networks (firmware/generated/accel_cases.h), same comparisons. The core is reached only through its AXI-Lite port:
//   scalars and 64-bit pointers  -> single registers
//   input_vec, state, outputs    -> memory windows (arrays) at fixed offsets
//   weights                      -> the core reads them itself from DDR (m_axi), we only give it the addresses
//
// 1. basic sanity first: can we see the core at all (control register, window read-back)?
// 2. every Nengo case, one core call per timestep, compare spikes / voltage / decoded / filtered with Nengo.
//
// Caches are switched off, so what the MicroBlaze writes is what the core reads (no flushing needed).
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "platform.h"
#include "xil_cache.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xparameters.h"

#include "accel_cases.h"      // Nengo ground truth + the weights (generated, see src/make_accel_reference_data.py)
#include "lif_accel_regs.h"   // register offsets (generated from the IP's driver header)

// The base address is NOT taken from the BSP: xparameters.h lists the core at the address the CORE'S OWN master port
// sees it at (0x80020000, because the core's master segments still include its own control port), while the
// MicroBlaze reaches it at 0xA0000000 (Address Editor: microblaze_0 > lif_accel_0). Using XPAR_..._BASEADDR would
// make every access miss the core. Override with -DSNN_ACCEL_BASE=0x... if the block design changes.
#ifndef SNN_ACCEL_BASE
#define SNN_ACCEL_BASE 0xA0000000u
#endif
#define ACCEL_BASE SNN_ACCEL_BASE

#ifndef ACCEL_MAX_STEPS           // -DACCEL_MAX_STEPS=N to run only the first N timesteps of each case
#define ACCEL_MAX_STEPS 1000000
#endif

// ----------------------------------------------------------------------------------------- register access
static inline void wr(uint32_t off, uint32_t v) { Xil_Out32(ACCEL_BASE + off, v); }
static inline uint32_t rd(uint32_t off) { return Xil_In32(ACCEL_BASE + off); }
static inline uint32_t f2u(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static inline float u2f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
// A 64-bit pointer register is two 32-bit words, low then high. The MicroBlaze is 32-bit, so the high word is 0.
static inline void wr_ptr(uint32_t off, const void* p) { wr(off, (uint32_t)(uintptr_t)p); wr(off + 4, 0); }

static void win_write(uint32_t base, const float* v, int n) { for (int i = 0; i < n; ++i) wr(base + 4 * i, f2u(v[i])); }
static void win_read(uint32_t base, float* v, int n) { for (int i = 0; i < n; ++i) v[i] = u2f(rd(base + 4 * i)); }
static void win_zero(uint32_t base, int depth) { for (int i = 0; i < depth; ++i) wr(base + 4 * i, 0); }

// ap_ctrl bits: 0 start, 1 done (clears when read), 2 idle, 3 ready
static bool call_core(int* status) {
  for (uint32_t i = 0; i < 1000000 && !(rd(ACCEL_ADDR_AP_CTRL) & 4); ++i) {}   // wait until idle
  wr(ACCEL_ADDR_AP_CTRL, 1);
  for (uint32_t i = 0; i < 10000000; ++i) {
    if (rd(ACCEL_ADDR_AP_CTRL) & 2) { *status = (int)rd(ACCEL_ADDR_STATUS_DATA); return true; }
  }
  return false;                                                                  // never finished
}

// ----------------------------------------------------------------------------------------- printing
// xil_printf has no floating point, so print a double as d.ddde-x
static void print_e(const char* label, double v) {
  if (!(v == v)) { xil_printf("%snan", label); return; }
  if (v == 0.0) { xil_printf("%s0", label); return; }
  int e = (int)floor(log10(v));
  double m = v / pow(10.0, e);
  int mi = (int)(m * 100.0 + 0.5);
  if (mi >= 1000) { mi /= 10; ++e; }
  xil_printf("%s%d.%02de%d", label, mi / 100, mi % 100, e);
}

// ----------------------------------------------------------------------------------------- 1. sanity
static int sanity() {
  int fails = 0;
  xil_printf("\n\r-- 1. can the MicroBlaze see the core? (base 0x%08x)\n\r", (unsigned)ACCEL_BASE);
  const uint32_t ctrl = rd(ACCEL_ADDR_AP_CTRL);
  xil_printf("   AP_CTRL = 0x%08x   (bit 2 = idle, expected 1 after reset): %s\n\r", (unsigned)ctrl,
             (ctrl & 4) ? "ok" : "NOT idle");
  fails += !(ctrl & 4);

  // a scalar register holds what we write
  wr(ACCEL_ADDR_N_NEURONS_DATA, 0x12345678u);
  const uint32_t back = rd(ACCEL_ADDR_N_NEURONS_DATA);
  xil_printf("   scalar register read-back: wrote 0x12345678, read 0x%08x: %s\n\r", (unsigned)back,
             back == 0x12345678u ? "ok" : "FAIL");
  fails += back != 0x12345678u;

  // an array window holds what we write (state window, depth words)
  const int depth = ACCEL_DEPTH_PREVIOUS_VOLTAGE;
  int bad = 0;
  for (int i = 0; i < depth; ++i) wr(ACCEL_ADDR_PREVIOUS_VOLTAGE_BASE + 4 * i, 0xA5A50000u + i);
  for (int i = 0; i < depth; ++i) bad += rd(ACCEL_ADDR_PREVIOUS_VOLTAGE_BASE + 4 * i) != 0xA5A50000u + i;
  xil_printf("   array window read-back (%d words at 0x%03x): %d mismatches: %s\n\r", depth,
             (unsigned)ACCEL_ADDR_PREVIOUS_VOLTAGE_BASE, bad, bad == 0 ? "ok" : "FAIL");
  fails += bad != 0;
  win_zero(ACCEL_ADDR_PREVIOUS_VOLTAGE_BASE, depth);
  return fails;
}

// ----------------------------------------------------------------------------------------- 2. Nengo cases
struct Result { int steps = 0, spikes = 0, flips = 0, bad_status = 0, timeouts = 0;
                double amp = 0, volt = 0, dec = 0, out = 0; };

// same thresholds as the C testbench against float64 Nengo
static const double kAmpTol = 1e-6, kVoltTol = 2e-4, kDecTol = 1e-4, kOutTol = 1e-5;

static Result run_case(const AccelCase& c) {
  Result r;
  // weights: the core reads them from DDR itself; the generated arrays already have the layout it expects
  //   encoders[n * dim + d]  decoders[d * n + n]  bias[n]
  wr_ptr(ACCEL_ADDR_ENCODERS_ADDR_DATA, c.enc);
  wr_ptr(ACCEL_ADDR_DECODERS_ADDR_DATA, c.dec);
  wr_ptr(ACCEL_ADDR_DECODERS_FB_ADDR_DATA, c.dec);   // feedback is off; any valid address will do
  wr_ptr(ACCEL_ADDR_BIAS_ADDR_DATA, c.bias);
  wr(ACCEL_ADDR_N_NEURONS_DATA, (uint32_t)c.n);
  wr(ACCEL_ADDR_DIM_DATA, (uint32_t)c.dims);
  wr(ACCEL_ADDR_DT_DATA, f2u(c.dt));
  wr(ACCEL_ADDR_TAU_RC_DATA, f2u(c.tau_rc));
  wr(ACCEL_ADDR_TAU_REF_DATA, f2u(c.tau_ref));
  wr(ACCEL_ADDR_MIN_VOLTAGE_DATA, f2u(0.0f));
  wr(ACCEL_ADDR_TAU_SYNAPSE_DATA, f2u(c.tau_syn));   // 0 = no synapse
  wr(ACCEL_ADDR_PES_LEARN_DATA, 0);
  wr(ACCEL_ADDR_LEARNING_RATE_DATA, 0);
  wr(ACCEL_ADDR_PRE_SYNAPSE_DATA, 0);
  wr(ACCEL_ADDR_FEEDBACK_DATA, 0);
  wr(ACCEL_ADDR_FB_TRANSFORM_DATA, 0);
  wr(ACCEL_ADDR_TAU_FB_DATA, 0);
  // a new run starts from zero state: voltages, refractory timers and the synapse state
  win_zero(ACCEL_ADDR_PREVIOUS_VOLTAGE_BASE, ACCEL_DEPTH_PREVIOUS_VOLTAGE);
  win_zero(ACCEL_ADDR_REFRACTORY_TIME_BASE, ACCEL_DEPTH_REFRACTORY_TIME);
  win_zero(ACCEL_ADDR_FILTERED_BASE, ACCEL_DEPTH_FILTERED);

  float spikes[ACCEL_DEPTH_SPIKES_OUT], volt[ACCEL_DEPTH_VOLTAGE_OUT], dec[ACCEL_DEPTH_DECODED_VEC],
      out[ACCEL_DEPTH_FILTERED_VEC];
  const int steps = c.steps < ACCEL_MAX_STEPS ? c.steps : ACCEL_MAX_STEPS;
  for (int step = 0; step < steps; ++step) {
    wr(ACCEL_ADDR_RELOAD_DATA, step == 0 ? 1 : 0);          // first call loads the weights and constants
    win_write(ACCEL_ADDR_INPUT_VEC_BASE, &c.x[step * c.dims], c.dims);
    int status = -1;
    if (!call_core(&status)) { ++r.timeouts; break; }
    if (status != 0) ++r.bad_status;

    win_read(ACCEL_ADDR_SPIKES_OUT_BASE, spikes, c.n);
    win_read(ACCEL_ADDR_VOLTAGE_OUT_BASE, volt, c.n);
    win_read(ACCEL_ADDR_DECODED_VEC_BASE, dec, c.dims);
    win_read(ACCEL_ADDR_FILTERED_VEC_BASE, out, c.dims);
    ++r.steps;

    for (int i = 0; i < c.n; ++i) {
      const float want = c.spikes[step * c.n + i];
      if (want > 0.0f) ++r.spikes;
      if ((want > 0.0f) != (spikes[i] > 0.0f)) ++r.flips;
      else if (want > 0.0f) { double e = fabs(spikes[i] - want) / want; if (e > r.amp) r.amp = e; }
      double ev = fabs(volt[i] - c.voltage[step * c.n + i]); if (ev > r.volt) r.volt = ev;
    }
    for (int d = 0; d < c.dims; ++d) {
      double ed = fabs(dec[d] - c.decoded[step * c.dims + d]); if (ed > r.dec) r.dec = ed;
      double eo = fabs(out[d] - c.out[step * c.dims + d]);
      if (!(eo <= r.out)) r.out = (eo == eo) ? eo : 1e30;       // a NaN counts as a huge error
    }
  }
  return r;
}

static bool passes(const Result& r, const AccelCase& c) {
  const int want_steps = c.steps < ACCEL_MAX_STEPS ? c.steps : ACCEL_MAX_STEPS;
  return r.timeouts == 0 && r.bad_status == 0 && r.steps == want_steps && r.flips == 0 && r.amp <= kAmpTol &&
         r.volt <= kVoltTol && r.dec <= kDecTol && r.out <= kOutTol;
}

int main() {
  init_platform();
  Xil_DCacheDisable();
  Xil_ICacheDisable();
  print("\n\n\n\nLIF accelerator core on the MicroBlaze: board test\n\r");

  int failures = sanity();

  xil_printf("\n\r-- 2. Nengo networks, one core call per timestep\n\r");
  for (int i = 0; i < kNumAccelCases; ++i) {
    const AccelCase& c = kAccelCases[i];
    xil_printf("   %s: %d neurons, %d-D, %d steps ... ", c.name, c.n, c.dims, c.steps < ACCEL_MAX_STEPS ? c.steps : ACCEL_MAX_STEPS);
    const Result r = run_case(c);
    const bool ok = passes(r, c);
    failures += !ok;
    xil_printf("%s\n\r", ok ? "PASS" : "FAIL");
    xil_printf("      steps run %d, spikes %d, flips %d, bad status %d, timeouts %d\n\r", r.steps, r.spikes, r.flips,
               r.bad_status, r.timeouts);
    print_e("      max error: spike amplitude ", r.amp);
    print_e(", voltage ", r.volt);
    print_e(", decoded ", r.dec);
    print_e(", filtered ", r.out);
    print("\n\r");
  }

  xil_printf("\n\r%d failed checks\n\r", failures);
  print(failures == 0 ? "RESULT: PASS\n\r" : "RESULT: FAIL\n\r");
  cleanup_platform();
  return failures == 0 ? 0 : -1;
}
