// C-simulation testbench for the LIF accelerator core (lif_accel.cpp, top function lif_accel).
//
// It plays the part of the MicroBlaze driver: lays the weights out in "memory", zeroes the state
// arrays, writes one input per timestep, calls the core once per timestep, and compares what the
// core wrote to its output arrays with what Nengo produced (firmware/generated/accel_cases.h,
// from src/make_accel_reference_data.py).
//
//   per timestep, per case:  spikes   (must match Nengo exactly, amplitude 1/dt)
//                            voltage  (after the step)
//                            decoded  (spikes times decoders, before the synapse)
//                            filtered (Nengo's output, i.e. after the synapse with its 1-step delay)
//   plus: reload between networks, the size check (status register), and a negative control that
//   proves the comparison can fail.
//
// Run it with Vitis HLS C-simulation: see run_csim.tcl next to this file. (A plain g++ build does not
// link, because hls::expf / hls::expm1f / hls::log1pf come from the HLS tool's own libraries.)
#include <cmath>
#include <cstdio>
#include <cstring>

// Two references, same networks: Nengo as usually run (float64, the default) and Nengo run in 32-bit
// precision (nengo.rc, -DACCEL_FLOAT32_REF), the like-for-like reference for a float32 core.
#ifdef ACCEL_FLOAT32_REF
#include "accel_cases_f32.h"
#else
#include "accel_cases.h"
#endif

#ifndef ENABLE_PES
#define ENABLE_PES 0
#endif
#if ENABLE_PES
#error "this testbench drives the inference-only build (ENABLE_PES=0)"
#endif

#define NEURONS_CAPACITY 32
#define MAX_DIM 128

// RTL co-simulation is slow (one RTL simulation per call): -DACCEL_MAX_STEPS=N runs only the first N
// timesteps of each case and skips the negative control. The default runs everything.
#ifndef ACCEL_MAX_STEPS
#define ACCEL_MAX_STEPS 1000000
#endif
// -DACCEL_MAX_CASES=N runs only the first N cases; -DACCEL_DEBUG prints the first steps of every case.
#ifndef ACCEL_MAX_CASES
#define ACCEL_MAX_CASES 1000
#endif

// The core, exactly as declared in lif_accel.cpp (ENABLE_PES == 0).
void lif_accel(
    float input_vec[MAX_DIM],
    float voltage_out[NEURONS_CAPACITY],
    float spikes_out[NEURONS_CAPACITY],
    float decoded_vec[MAX_DIM],
    float filtered_vec[MAX_DIM],
    volatile float *encoders_addr,
    volatile float *decoders_addr,
    volatile float *decoders_fb_addr,
    volatile float *bias_addr,
    float previous_voltage[NEURONS_CAPACITY],
    float refractory_time[NEURONS_CAPACITY],
    float filtered[MAX_DIM],
    int n_neurons, int dim, float dt, float tau_rc, float tau_ref, float min_voltage,
    float tau_synapse, bool pes_learn, float learning_rate, float pre_synapse, bool feedback,
    bool fb_transform, float tau_fb, bool reload, int *status);

// What lives outside the core: the AXI-Lite windows (inputs/outputs/state) and the memory the
// m_axi pointers point into (weights).
static float in_vec[MAX_DIM], v_out[NEURONS_CAPACITY], s_out[NEURONS_CAPACITY];
static float dec_vec[MAX_DIM], filt_vec[MAX_DIM];
static float state_v[NEURONS_CAPACITY], state_rt[NEURONS_CAPACITY], state_f[MAX_DIM];
static float w_enc[NEURONS_CAPACITY * MAX_DIM], w_dec[NEURONS_CAPACITY * MAX_DIM];
static float w_dec_fb[NEURONS_CAPACITY * MAX_DIM], w_bias[NEURONS_CAPACITY];

// Layouts the core expects (see its "if (build)" block):
//   encoders_addr[n * dim + d]        decoders_addr[d * n_neurons + n]        bias_addr[n]
static void load_weights(const AccelCase& c) {
  memset(w_enc, 0, sizeof(w_enc));
  memset(w_dec, 0, sizeof(w_dec));
  memset(w_bias, 0, sizeof(w_bias));
  memcpy(w_enc, c.enc, sizeof(float) * c.n * c.dims);
  memcpy(w_dec, c.dec, sizeof(float) * c.dims * c.n);
  memcpy(w_bias, c.bias, sizeof(float) * c.n);
}

// What the driver must do before a new run: neuron voltages, refractory timers and the synapse
// state start at zero (these are the three state windows of the core).
static void reset_state() {
  memset(state_v, 0, sizeof(state_v));
  memset(state_rt, 0, sizeof(state_rt));
  memset(state_f, 0, sizeof(state_f));
}

static int call_core(int n, int dims, float dt, float tau_rc, float tau_ref, float tau_syn,
                     bool reload) {
  int status = -1;
  lif_accel(in_vec, v_out, s_out, dec_vec, filt_vec, w_enc, w_dec, w_dec_fb, w_bias, state_v,
             state_rt, state_f, n, dims, dt, tau_rc, tau_ref, /*min_voltage=*/0.0f, tau_syn,
             /*pes_learn=*/false, 0.0f, 0.0f, /*feedback=*/false, /*fb_transform=*/false, 0.0f,
             reload, &status);
  return status;
}

struct Result {
  int steps_run = 0, spikes_expected = 0, flips = 0, bad_status = 0;
  double amp_err = 0, v_err = 0, dec_err = 0, out_err = 0;
  double out_range = 0;
};

static Result run_case(const AccelCase& c, bool reload) {
  Result r;
  load_weights(c);
  reset_state();
  r.steps_run = c.steps < ACCEL_MAX_STEPS ? c.steps : ACCEL_MAX_STEPS;
  for (int step = 0; step < r.steps_run; ++step) {
    for (int d = 0; d < c.dims; ++d) in_vec[d] = c.x[step * c.dims + d];
    if (call_core(c.n, c.dims, c.dt, c.tau_rc, c.tau_ref, c.tau_syn, reload && step == 0) != 0)
      ++r.bad_status;
    for (int i = 0; i < c.n; ++i) {
      const float want = c.spikes[step * c.n + i];
      const float got = s_out[i];
      if (want > 0.0f) ++r.spikes_expected;
      if ((want > 0.0f) != (got > 0.0f)) {
        ++r.flips;
      } else if (want > 0.0f) {
        r.amp_err = fmax(r.amp_err, fabs(got - want) / want);
      }
      r.v_err = fmax(r.v_err, fabs(v_out[i] - c.voltage[step * c.n + i]));
    }
#ifdef ACCEL_DEBUG
    if (step < 40) {
      int sp = 0;
      for (int i = 0; i < c.n; ++i) sp += s_out[i] > 0.0f;
      std::printf("  dbg %s step %2d: spikes got %d  decoded[0] want % .5f got % .5f | filtered[0] want % .5f got % .5f\n",
                  c.name, step, sp, c.decoded[step * c.dims], dec_vec[0], c.out[step * c.dims], filt_vec[0]);
      std::printf("      decoded_vec[0..4] = % .5f % .5f % .5f % .5f % .5f   spikes_out[0..1] = % .1f % .1f\n",
                  dec_vec[0], dec_vec[1], dec_vec[2], dec_vec[3], dec_vec[4], s_out[0], s_out[1]);
    }
#endif
    for (int d = 0; d < c.dims; ++d) {
      r.dec_err = fmax(r.dec_err, fabs(dec_vec[d] - c.decoded[step * c.dims + d]));
      const double e = fabs(filt_vec[d] - c.out[step * c.dims + d]);
      // written so that a NaN counts as a big error
      r.out_err = (e <= r.out_err) ? r.out_err : (e == e ? e : 1e30);
      r.out_range = fmax(r.out_range, fabs(c.out[step * c.dims + d]));
    }
  }
  return r;
}

// Pass thresholds: float32 arithmetic against Nengo's float64 differs by rounding only; a wrong
// spike moves a decoded value by far more than these.
//
// kVoltTol depends on the reference. Against float64 Nengo it is 2e-4: the first run showed 4.8e-5
// (slow_dt) and 1.3e-5 (ens30_5d), and an independent float32 NumPy copy of this algorithm deviates
// from float64 Nengo by the same amount (1.3e-5 and 4.8e-5..1.1e-4) at the same spots: a neuron with
// J ~ 1 on the step right after a spike, where t_spike = dt + tau_rc*log1p(-(v-1)/(J-1)) divides by
// J-1 and the float32 error is amplified, then decays through the leak. Against float32 Nengo the
// same core is within 8e-6, so the tolerance is 2e-5. Spikes (exact, no flips) and the outputs
// (1e-5) are strict in both.
#ifdef ACCEL_FLOAT32_REF
static const double kVoltTol = 2e-5;
#else
static const double kVoltTol = 2e-4;
#endif
static const double kAmpTol = 1e-6, kDecTol = 1e-4, kOutTol = 1e-5;

static bool passes(const Result& r) {
  return r.bad_status == 0 && r.flips == 0 && r.amp_err <= kAmpTol && r.v_err <= kVoltTol &&
         r.dec_err <= kDecTol && r.out_err <= kOutTol;
}

static void print_result(const AccelCase& c, const Result& r) {
  std::printf("%-12s n=%-2d dims=%-2d steps=%-4d spikes=%-5d | flips %d  amp %.1e  volt %.1e  "
              "decoded %.1e  filtered %.1e  (range +-%.2f) -> %s\n",
              c.name, c.n, c.dims, r.steps_run, r.spikes_expected, r.flips, r.amp_err, r.v_err,
              r.dec_err, r.out_err, r.out_range, passes(r) ? "PASS" : "FAIL");
}

// The core must refuse sizes it was not built for, report why, and not touch its outputs.
//
// "Not touched" is checked against a snapshot of real outputs, not a sentinel value: in RTL
// co-simulation the output-only arrays are not downloaded into the RTL, so a sentinel written by the
// testbench never reaches it, and the wrapper copies the RTL's own contents back after the call.
static int test_status(const AccelCase& c) {
  int failures = 0;
  load_weights(c);
  reset_state();
  // run until the first spike so the output arrays hold something that is not all zeros
  int first_spike_step = -1;
  for (int step = 0; step < c.steps && first_spike_step < 0; ++step) {
    for (int d = 0; d < c.dims; ++d) in_vec[d] = c.x[step * c.dims + d];
    call_core(c.n, c.dims, c.dt, c.tau_rc, c.tau_ref, c.tau_syn, step == 0);
    for (int i = 0; i < c.n; ++i) if (s_out[i] > 0.0f) first_spike_step = step;
  }
  if (first_spike_step < 0) {
    std::printf("  status check needs a case with a spike\n");
    return 1;
  }
  float snap_s[NEURONS_CAPACITY], snap_v[NEURONS_CAPACITY], snap_d[MAX_DIM], snap_f[MAX_DIM];
  memcpy(snap_s, s_out, sizeof(snap_s));
  memcpy(snap_v, v_out, sizeof(snap_v));
  memcpy(snap_d, dec_vec, sizeof(snap_d));
  memcpy(snap_f, filt_vec, sizeof(snap_f));
  struct { int n, dims, want; const char* what; } bad[] = {
      {NEURONS_CAPACITY + 1, 1, 1, "n_neurons = capacity + 1"},
      {0, 1, 1, "n_neurons = 0"},
      {-3, 1, 1, "n_neurons < 0"},
      {2, MAX_DIM + 1, 2, "dim = max + 1"},
      {2, 0, 2, "dim = 0"},
  };
  for (const auto& b : bad) {
    const int st = call_core(b.n, b.dims, c.dt, c.tau_rc, c.tau_ref, c.tau_syn, true);
    const bool untouched = memcmp(snap_s, s_out, sizeof(snap_s)) == 0 &&
                           memcmp(snap_v, v_out, sizeof(snap_v)) == 0 &&
                           memcmp(snap_d, dec_vec, sizeof(snap_d)) == 0 &&
                           memcmp(snap_f, filt_vec, sizeof(snap_f)) == 0;
    const bool ok = st == b.want && untouched;
    std::printf("  status %-26s -> %d (want %d), outputs untouched: %s  %s\n", b.what, st, b.want,
                untouched ? "yes" : "NO", ok ? "ok" : "FAIL");
    failures += !ok;
  }
  // and a valid call afterwards works again and reports 0
  for (int d = 0; d < c.dims; ++d) in_vec[d] = c.x[d];
  const int st = call_core(c.n, c.dims, c.dt, c.tau_rc, c.tau_ref, c.tau_syn, true);
  std::printf("  status valid call afterwards       -> %d (want 0)  %s\n", st, st == 0 ? "ok" : "FAIL");
  failures += st != 0;
  return failures;
}

int main() {
  int failures = 0;
#ifdef ACCEL_FLOAT32_REF
  const char* precision = "float32";
#else
  const char* precision = "float64";
#endif
  std::printf("Accelerator core vs Nengo run in %s precision (thresholds: amp %.0e, volt %.0e, decoded %.0e, filtered %.0e)\n\n",
              precision, kAmpTol, kVoltTol, kDecTol, kOutTol);

  std::printf("1. every case, reload at the first step of each (the core keeps weights between calls):\n");
  for (int i = 0; i < kNumAccelCases && i < ACCEL_MAX_CASES; ++i) {
    const Result r = run_case(kAccelCases[i], /*reload=*/true);
    print_result(kAccelCases[i], r);
    failures += !passes(r);
  }

#if ACCEL_MAX_STEPS >= 1000000
  std::printf("\n2. negative control: run '%s' right after '%s' WITHOUT reload. The core still holds\n"
              "   the previous network's weights, so this must fail (if it passed, the test would be blind):\n",
              kAccelCases[1].name, kAccelCases[0].name);
  run_case(kAccelCases[0], true);
  const Result stale = run_case(kAccelCases[1], /*reload=*/false);
  print_result(kAccelCases[1], stale);
  const bool detected = !passes(stale);
  std::printf("   mismatch detected: %s\n", detected ? "yes (good)" : "NO - the test cannot see stale weights");
  failures += !detected;
#else
  std::printf("\n2. negative control skipped (limited run, -DACCEL_MAX_STEPS=%d)\n", ACCEL_MAX_STEPS);
#endif

  std::printf("\n3. size check and status register:\n");
  failures += test_status(kAccelCases[0]);

  std::printf("\n%s (%d failed checks)\n", failures == 0 ? "TESTBENCH: PASS" : "TESTBENCH: FAIL", failures);
  return failures == 0 ? 0 : 1;
}
