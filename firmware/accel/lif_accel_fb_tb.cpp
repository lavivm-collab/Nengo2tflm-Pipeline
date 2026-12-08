// C-simulation testbench for the core's recurrent (feedback) path: an ensemble connected back to itself.
//
// Same idea as lif_accel_tb.cpp, which tests the feed-forward path: one core call per timestep, compared with
// Nengo (kAccelFbCases in firmware/generated/accel_cases.h). Here the loop is closed INSIDE the core
// (feedback=1): the processor only sends the outside input, and the core adds the value it saved on the
// previous step (local_fb).
//
// Checks:
//   1. every recurrent network matches Nengo with its own feedback decoders (fb_transform=1)
//   2. where the loop carries exactly what is output, reusing the output decoders (fb_transform=0) matches too
//   3. negative controls that MUST fail: feedback switched off; fb_transform=0 where the functions differ;
//      a transposed feedback matrix
//   4. reload clears the loop state: running the same network twice gives the same result
//
// Printed first, as check 0: the loop inside the core must be BIT-IDENTICAL to the same loop closed by this testbench
// around the core's feed-forward path (feedback=0), which lif_accel_tb.cpp verifies. This separates "the loop is built
// wrong" from "float32 rounding drifts away from Nengo", which a recurrent network amplifies.
//
// local_fb is internal to the core (no register window), so the only way to clear it is a call with reload=1.
//
// Run it with Vitis HLS C-simulation: run_csim_fb.tcl next to this file.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include <hls_math.h>

#ifdef ACCEL_FLOAT32_REF
#include "accel_cases_f32.h"
#else
#include "accel_cases.h"
#endif

#define NEURONS_CAPACITY 32
#define MAX_DIM 128

#ifndef ACCEL_MAX_STEPS
#define ACCEL_MAX_STEPS 1000000
#endif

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

static float in_vec[MAX_DIM], v_out[NEURONS_CAPACITY], s_out[NEURONS_CAPACITY];
static float dec_vec[MAX_DIM], filt_vec[MAX_DIM];
static float state_v[NEURONS_CAPACITY], state_rt[NEURONS_CAPACITY], state_f[MAX_DIM];
static float w_enc[NEURONS_CAPACITY * MAX_DIM], w_dec[NEURONS_CAPACITY * MAX_DIM];
static float w_dec_fb[NEURONS_CAPACITY * MAX_DIM], w_bias[NEURONS_CAPACITY];

struct Mode { bool feedback, fb_transform, transpose; };

struct Result {
  int steps_run = 0, spikes_expected = 0, flips = 0, bad_status = 0, first_flip = -1;
  double v_err = 0, dec_err = 0, out_err = 0;
};

// everything the core produced, step by step, for the bit-exact comparison
static std::vector<float> trace_int, trace_ext;

// external=true: feedback=0 in the core; the testbench keeps the loop state and adds it to the input itself
static Result run_case(const AccelFbCase& f, Mode m, std::vector<float>* trace = nullptr, bool external = false) {
  const AccelCase& c = f.base;
  Result r;
  memset(w_enc, 0, sizeof(w_enc));
  memset(w_dec, 0, sizeof(w_dec));
  memset(w_dec_fb, 0, sizeof(w_dec_fb));
  memset(w_bias, 0, sizeof(w_bias));
  memcpy(w_enc, c.enc, sizeof(float) * c.n * c.dims);
  memcpy(w_dec, c.dec, sizeof(float) * c.dims * c.n);
  memcpy(w_bias, c.bias, sizeof(float) * c.n);
  // layout the core expects: decoders_fb_addr[d * n_neurons + n]
  for (int d = 0; d < c.dims; ++d)
    for (int n = 0; n < c.n; ++n)
      // transpose = the realistic mistake: the matrix handed over neuron-major (n x dims) instead of dims x n
      w_dec_fb[m.transpose ? n * c.dims + d : d * c.n + n] = f.dec_fb[d * c.n + n];
  memset(state_v, 0, sizeof(state_v));
  memset(state_rt, 0, sizeof(state_rt));
  memset(state_f, 0, sizeof(state_f));

  r.steps_run = c.steps < ACCEL_MAX_STEPS ? c.steps : ACCEL_MAX_STEPS;
  float state[MAX_DIM] = {0};
  const float a = hls::expf(-c.dt / f.tau_fb), b = -hls::expm1f(-c.dt / f.tau_fb);
  if (trace) trace->clear();
  for (int step = 0; step < r.steps_run; ++step) {
    for (int d = 0; d < c.dims; ++d)
      in_vec[d] = external ? c.x[step * c.dims + d] + state[d] : c.x[step * c.dims + d];
    int status = -1;
    lif_accel(in_vec, v_out, s_out, dec_vec, filt_vec, w_enc, w_dec, w_dec_fb, w_bias, state_v, state_rt, state_f,
              c.n, c.dims, c.dt, c.tau_rc, c.tau_ref, 0.0f, c.tau_syn, false, 0.0f, 0.0f,
              external ? false : m.feedback, m.fb_transform, f.tau_fb, /*reload=*/step == 0, &status);
    if (status != 0) ++r.bad_status;
    if (trace) {
      trace->insert(trace->end(), s_out, s_out + c.n);
      trace->insert(trace->end(), v_out, v_out + c.n);
      trace->insert(trace->end(), dec_vec, dec_vec + c.dims);
      trace->insert(trace->end(), filt_vec, filt_vec + c.dims);
    }
    if (external) {
      for (int d = 0; d < c.dims; ++d) {
        float decoded = 0.0f;
        for (int i = 0; i < c.n; ++i) decoded += w_dec_fb[d * c.n + i] * s_out[i];
        state[d] = a * state[d] + b * decoded;
      }
    }
    for (int i = 0; i < c.n; ++i) {
      const float want = c.spikes[step * c.n + i];
      if (want > 0.0f) ++r.spikes_expected;
      if ((want > 0.0f) != (s_out[i] > 0.0f)) {
        ++r.flips;
        if (r.first_flip < 0) r.first_flip = step;
      }
      r.v_err = fmax(r.v_err, fabs(v_out[i] - c.voltage[step * c.n + i]));
    }
    for (int d = 0; d < c.dims; ++d) {
      r.dec_err = fmax(r.dec_err, fabs(dec_vec[d] - c.decoded[step * c.dims + d]));
      const double e = fabs(filt_vec[d] - c.out[step * c.dims + d]);
      r.out_err = (e <= r.out_err) ? r.out_err : (e == e ? e : 1e30);   // NaN counts as a big error
    }
  }
  return r;
}

// Same thresholds as lif_accel_tb.cpp
#ifdef ACCEL_FLOAT32_REF
static const double kVoltTol = 2e-5;
#else
static const double kVoltTol = 2e-4;
#endif
static const double kDecTol = 1e-4, kOutTol = 1e-5;

static bool passes(const Result& r) {
  return r.bad_status == 0 && r.flips == 0 && r.v_err <= kVoltTol && r.dec_err <= kDecTol && r.out_err <= kOutTol;
}

static void print_result(const AccelFbCase& f, const char* mode, const Result& r, const char* verdict) {
  std::printf("%-11s %-22s steps=%-4d spikes=%-5d | flips %-5d first %-4d volt %.1e  decoded %.1e  filtered %.1e -> %s\n",
              f.base.name, mode, r.steps_run, r.spikes_expected, r.flips, r.first_flip, r.v_err, r.dec_err,
              r.out_err, verdict);
}

int main() {
  int failures = 0;
  const Mode own = {true, true, false}, reuse = {true, false, false}, off = {false, false, false},
             swapped = {true, true, true};

#ifdef ACCEL_FB_QUICK
  // RTL co-simulation is slow (one RTL simulation per call): only the recurrent networks with their own feedback
  // decoders, compared with Nengo, over the first ACCEL_MAX_STEPS steps.
  for (int i = 0; i < kNumAccelFbCases; ++i) {
    const Result r = run_case(kAccelFbCases[i], own);
    print_result(kAccelFbCases[i], "fb_transform=1", r, passes(r) ? "PASS" : "FAIL");
    failures += !passes(r);
  }
  std::printf("\n%s (%d failed checks)\n", failures == 0 ? "FEEDBACK QUICK: PASS" : "FEEDBACK QUICK: FAIL", failures);
  return failures == 0 ? 0 : 1;
#endif
  std::printf("0. loop inside the core vs the same loop closed outside it (must be bit-identical):\n");
  for (int i = 0; i < kNumAccelFbCases; ++i) {
    run_case(kAccelFbCases[i], own, &trace_int, false);
    run_case(kAccelFbCases[i], own, &trace_ext, true);
    size_t differ = 0;
    for (size_t k = 0; k < trace_int.size() && k < trace_ext.size(); ++k)
      differ += memcmp(&trace_int[k], &trace_ext[k], sizeof(float)) != 0;
    const bool same = trace_int.size() == trace_ext.size() && !trace_int.empty() && differ == 0;
    std::printf("%-11s %zu values compared, %zu differ -> %s\n", kAccelFbCases[i].base.name, trace_int.size(), differ,
                same ? "PASS" : "FAIL");
    failures += !same;
  }

  std::printf("\n1. recurrent networks, own feedback decoders (must match Nengo):\n");
  for (int i = 0; i < kNumAccelFbCases; ++i) {
    const Result r = run_case(kAccelFbCases[i], own);
    print_result(kAccelFbCases[i], "fb_transform=1", r, passes(r) ? "PASS" : "FAIL");
    failures += !passes(r);
  }

  std::printf("\n2. loop carries exactly the output: output decoders reused (must match Nengo):\n");
  for (int i = 0; i < kNumAccelFbCases; ++i) {
    if (!kAccelFbCases[i].same_function) continue;
    const Result r = run_case(kAccelFbCases[i], reuse);
    print_result(kAccelFbCases[i], "fb_transform=0", r, passes(r) ? "PASS" : "FAIL");
    failures += !passes(r);
  }

  std::printf("\n3. negative controls (each MUST be detected):\n");
  for (int i = 0; i < kNumAccelFbCases; ++i) {
    const AccelFbCase& f = kAccelFbCases[i];
    Result r = run_case(f, off);
    print_result(f, "feedback off", r, !passes(r) ? "detected" : "NOT DETECTED");
    failures += passes(r);
    if (!f.same_function) {
      r = run_case(f, reuse);
      print_result(f, "wrong: fb_transform=0", r, !passes(r) ? "detected" : "NOT DETECTED");
      failures += passes(r);
    }
    if (f.base.dims > 1) {
      r = run_case(f, swapped);
      print_result(f, "wrong: transposed", r, !passes(r) ? "detected" : "NOT DETECTED");
      failures += passes(r);
    }
  }

  std::printf("\n4. reload clears the loop state (same network twice):\n");
  run_case(kAccelFbCases[0], own);
  const Result again = run_case(kAccelFbCases[0], own);
  print_result(kAccelFbCases[0], "second run", again, passes(again) ? "PASS" : "FAIL");
  failures += !passes(again);

  std::printf("\n%s (%d failed checks)\n", failures == 0 ? "FEEDBACK TESTBENCH: PASS" : "FEEDBACK TESTBENCH: FAIL", failures);
  return failures == 0 ? 0 : 1;
}
