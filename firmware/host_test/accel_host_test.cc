// Host test of the LIFEnsembleAccel TFLM kernel, run on a normal computer with the REAL TFLM interpreter.
//
// What runs here is what runs on the board, except the last inch:
//   converter's fused .tflite  ->  TFLM MicroInterpreter  ->  LIFEnsembleAccel kernel (lif_ensemble_accel.cc)
//        software backend: plain C++ arithmetic
//        hardware backend: the kernel writes/reads registers exactly as it does on the MicroBlaze (accel_bus.h,
//                          SNN_ACCEL_BUS_EXTERNAL) and THIS FILE answers them with a model of the AXI-Lite slave:
//                          a register file whose scalar registers and array windows sit at the offsets of the real
//                          IP (lif_accel_regs.h, generated from the IP's driver), and an AP_CTRL that runs the real
//                          HLS source of the core (firmware/accel/lif_accel.cpp, libm in place of HLS math cores) when
//                          start is written, reading the weights through the pointer registers.
//
// For every network in fused_cases.h (Nengo's own input and output for it, from src/make_reference_data.py):
//   * software backend vs Nengo, hardware backend vs Nengo, hardware vs software
//   * the same Nengo network converted WITHOUT fusion (device_cases.h, the four stock ops) vs Nengo, and fused vs
//     unfused, which proves the fusion changes the arithmetic by no more than float32 rounding
//   * a negative control: a core that adds 5e-3 to its output must be caught
//   * one more check of the register traffic: registers a driver must set (sizes, constants, reload, weight pointers)
//     hold what the model says when the core starts
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "accel_bus.h"
#include "lif_accel_regs.h"
#include "snn_kernels.h"
#include "device_cases.h"
#include "fused_cases.h"

// ------------------------------------------------------------------------------------------ the real HLS core
#define NEURONS_CAPACITY 32
#define MAX_DIM 128
void lif_accel(float input_vec[MAX_DIM], float voltage_out[NEURONS_CAPACITY], float spikes_out[NEURONS_CAPACITY],
               float decoded_vec[MAX_DIM], float filtered_vec[MAX_DIM], volatile float* encoders_addr,
               volatile float* decoders_addr, volatile float* decoders_fb_addr, volatile float* bias_addr,
               float previous_voltage[NEURONS_CAPACITY], float refractory_time[NEURONS_CAPACITY],
               float filtered[MAX_DIM], int n_neurons, int dim, float dt, float tau_rc, float tau_ref,
               float min_voltage, float tau_synapse, bool pes_learn, float learning_rate, float pre_synapse,
               bool feedback, bool fb_transform, float tau_fb, bool reload, int* status);

// ------------------------------------------------------------------------------------------ the AXI-Lite slave
namespace fake {
uint32_t regs[0xC00 / 4];
bool done_pending = false;
int starts = 0;
float fault = 0.0f;               // added to every output the "hardware" produces (negative control)
std::vector<const void*> handles;  // what SnnBusAddress hands out: index + 1 (the host has 64-bit pointers)

// snapshot of the register file at the last start, for the traffic check
struct Snapshot { int n, dim, reload; float dt, tau_rc, tau_ref, tau_syn; bool feedback, pes; const void *enc, *dec, *bias; };
Snapshot last;

float* F(uint32_t off) { return reinterpret_cast<float*>(&regs[off / 4]); }
float Float(uint32_t off) { float f; std::memcpy(&f, &regs[off / 4], 4); return f; }
const void* Ptr(uint32_t off) {
  const uint32_t lo = regs[off / 4], hi = regs[off / 4 + 1];
  if (hi != 0 || lo == 0 || lo > handles.size()) {
    std::printf("  FAKE CORE: pointer register 0x%03x holds an address the model never handed out (0x%x%08x)\n", off, hi, lo);
    std::abort();
  }
  return handles[lo - 1];
}

void Run() {
  int status = 0;
  last = {int(regs[ACCEL_ADDR_N_NEURONS_DATA / 4]), int(regs[ACCEL_ADDR_DIM_DATA / 4]),
          int(regs[ACCEL_ADDR_RELOAD_DATA / 4] & 1), Float(ACCEL_ADDR_DT_DATA), Float(ACCEL_ADDR_TAU_RC_DATA),
          Float(ACCEL_ADDR_TAU_REF_DATA), Float(ACCEL_ADDR_TAU_SYNAPSE_DATA),
          (regs[ACCEL_ADDR_FEEDBACK_DATA / 4] & 1) != 0, (regs[ACCEL_ADDR_PES_LEARN_DATA / 4] & 1) != 0,
          Ptr(ACCEL_ADDR_ENCODERS_ADDR_DATA), Ptr(ACCEL_ADDR_DECODERS_ADDR_DATA), Ptr(ACCEL_ADDR_BIAS_ADDR_DATA)};
  lif_accel(F(ACCEL_ADDR_INPUT_VEC_BASE), F(ACCEL_ADDR_VOLTAGE_OUT_BASE), F(ACCEL_ADDR_SPIKES_OUT_BASE),
            F(ACCEL_ADDR_DECODED_VEC_BASE), F(ACCEL_ADDR_FILTERED_VEC_BASE),
            (volatile float*)Ptr(ACCEL_ADDR_ENCODERS_ADDR_DATA), (volatile float*)Ptr(ACCEL_ADDR_DECODERS_ADDR_DATA),
            (volatile float*)Ptr(ACCEL_ADDR_DECODERS_FB_ADDR_DATA), (volatile float*)Ptr(ACCEL_ADDR_BIAS_ADDR_DATA),
            F(ACCEL_ADDR_PREVIOUS_VOLTAGE_BASE), F(ACCEL_ADDR_REFRACTORY_TIME_BASE), F(ACCEL_ADDR_FILTERED_BASE),
            last.n, last.dim, last.dt, last.tau_rc, last.tau_ref, Float(ACCEL_ADDR_MIN_VOLTAGE_DATA), last.tau_syn,
            last.pes, Float(ACCEL_ADDR_LEARNING_RATE_DATA), Float(ACCEL_ADDR_PRE_SYNAPSE_DATA), last.feedback,
            (regs[ACCEL_ADDR_FB_TRANSFORM_DATA / 4] & 1) != 0, Float(ACCEL_ADDR_TAU_FB_DATA), last.reload != 0,
            &status);
  regs[ACCEL_ADDR_STATUS_DATA / 4] = static_cast<uint32_t>(status);
  if (fault != 0.0f)
    for (int k = 0; k < last.dim; ++k) F(ACCEL_ADDR_FILTERED_VEC_BASE)[k] += fault;
  ++starts;
  done_pending = true;
}
}  // namespace fake

uint32_t SnnBusRead(uint32_t offset) {
  if (offset == ACCEL_ADDR_AP_CTRL) {
    uint32_t v = 4 | 8;              // idle, ready (the model completes a run inside the start write)
    if (fake::done_pending) { v |= 2; fake::done_pending = false; }   // ap_done clears on read
    return v;
  }
  return fake::regs[offset / 4];
}
void SnnBusWrite(uint32_t offset, uint32_t value) {
  if (offset == ACCEL_ADDR_AP_CTRL) {
    if (value & 1) fake::Run();
    return;
  }
  fake::regs[offset / 4] = value;
}
uint32_t SnnBusAddress(const void* p) {
  for (size_t i = 0; i < fake::handles.size(); ++i)
    if (fake::handles[i] == p) return static_cast<uint32_t>(i + 1);
  fake::handles.push_back(p);
  return static_cast<uint32_t>(fake::handles.size());
}

// ------------------------------------------------------------------------------------------ the replay harness
static int g_failures = 0;
#define CHECK(cond, ...)           \
  do {                             \
    if (!(cond)) {                 \
      ++g_failures;                \
      std::printf("  FAIL: ");     \
      std::printf(__VA_ARGS__);    \
      std::printf("\n");           \
    }                              \
  } while (0)

alignas(16) static uint8_t arena[64 * 1024];

enum Backend { kUnfused, kSoftware, kHardware };

// Replays one case through a fresh interpreter; returns false if the interpreter could not be built or invoked.
static bool Replay(const DeviceCase& c, Backend b, std::vector<float>* out) {
  tflite::MicroErrorReporter reporter;
  const tflite::Model* model = tflite::GetModel(c.model);
  tflite::MicroMutableOpResolver<4> resolver;
  if (b == kUnfused) {
    resolver.AddFullyConnected();
    resolver.AddCustom("LIFSpikeLayer", tflite::ops::micro::Register_LIFSpikeLayer());
    resolver.AddCustom("HardwareSynapseLayer", tflite::ops::micro::Register_HardwareSynapseLayer());
  } else {
    resolver.AddCustom("LIFEnsembleAccel", b == kHardware ? tflite::ops::micro::Register_LIFEnsembleAccel()
                                                          : tflite::ops::micro::Register_LIFEnsembleSoftware());
  }
  tflite::MicroInterpreter interp(model, resolver, arena, sizeof(arena), &reporter);
  if (interp.AllocateTensors() != kTfLiteOk) { std::printf("  AllocateTensors failed for %s\n", c.name); return false; }
  TfLiteTensor* in = interp.input(0);
  TfLiteTensor* o = interp.output(0);
  if (in->bytes != c.in_dims * sizeof(float) || o->bytes != c.out_dims * sizeof(float)) {
    std::printf("  unexpected input/output size for %s\n", c.name);
    return false;
  }
  out->assign(size_t(c.steps) * c.out_dims, 0.0f);
  for (int s = 0; s < c.steps; ++s) {
    for (int d = 0; d < c.in_dims; ++d) in->data.f[d] = c.input[s * c.in_dims + d];
    if (interp.Invoke() != kTfLiteOk) { std::printf("  Invoke failed at step %d for %s\n", s, c.name); return false; }
    for (int d = 0; d < c.out_dims; ++d) (*out)[s * c.out_dims + d] = o->data.f[d];
  }
  return true;
}

static float MaxDiff(const std::vector<float>& a, const float* b) {
  float m = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const float e = std::fabs(a[i] - b[i]);
    if (!(e <= m)) m = e;   // a NaN becomes the max
  }
  return m;
}

int main() {
  std::printf("LIFEnsembleAccel kernel on the host (real TFLM interpreter; hardware backend on a model of the core)\n");
  for (int i = 0; i < kNumFusedCases; ++i) {
    const DeviceCase& c = kFusedCases[i];
    std::printf("\n=== %s: %d neurons, %d-D, %d steps ===\n", c.name, c.neurons, c.in_dims, c.steps);
    std::vector<float> sw, hw;
    fake::handles.clear();
    const int starts0 = fake::starts;
    const bool ok_sw = Replay(c, kSoftware, &sw);
    CHECK(ok_sw, "software backend could not replay");
    if (c.neurons > ACCEL_DEPTH_SPIKES_OUT || c.in_dims > ACCEL_DEPTH_INPUT_VEC) {
      // bigger than the core: the hardware kernel must refuse the model when the interpreter prepares it (the
      // error line above is that refusal), never run it and corrupt memory; the software backend still runs it
      std::printf("  larger than the core (%d x %d): the hardware backend must refuse it\n", ACCEL_DEPTH_SPIKES_OUT, ACCEL_DEPTH_INPUT_VEC);
      const bool ok_big = Replay(c, kHardware, &hw);
      CHECK(!ok_big, "the hardware kernel accepted a model larger than the core");
      CHECK(fake::starts == starts0, "the core was started for a model it cannot hold");
      if (ok_sw) {
        const float e = MaxDiff(sw, c.expected);
        std::printf("  max |software - Nengo| = %.3e   (tolerance %.1e)\n", e, c.tolerance);
        CHECK(e <= c.tolerance, "software backend is off by %.3e", e);
      }
      continue;
    }
    const bool ok_hw = Replay(c, kHardware, &hw);
    CHECK(ok_hw, "hardware backend could not replay");
    if (!(ok_sw && ok_hw)) continue;
    CHECK(fake::starts - starts0 == c.steps, "core started %d times, expected one per step (%d)", fake::starts - starts0, c.steps);
    const float e_sw = MaxDiff(sw, c.expected), e_hw = MaxDiff(hw, c.expected);
    float e_hs = 0;
    for (size_t k = 0; k < sw.size(); ++k) e_hs = std::fmax(e_hs, std::fabs(sw[k] - hw[k]));
    std::printf("  max |software - Nengo| = %.3e\n  max |hardware - Nengo| = %.3e\n  max |hardware - software| = %.3e"
                "   (tolerance %.1e)\n", e_sw, e_hw, e_hs, c.tolerance);
    CHECK(e_sw <= c.tolerance, "software backend is off by %.3e", e_sw);
    CHECK(e_hw <= c.tolerance, "hardware backend is off by %.3e", e_hw);
    CHECK(e_hs <= c.tolerance, "the two backends disagree by %.3e", e_hs);

    // the register traffic of the last start: what the model says must be in the core's registers
    CHECK(fake::last.n == c.neurons && fake::last.dim == c.in_dims, "sizes in the registers: %d x %d", fake::last.n, fake::last.dim);
    CHECK(fake::last.reload == 0, "reload must be 0 after the first call");
    CHECK(!fake::last.feedback && !fake::last.pes, "feedback / PES must stay off");
    CHECK(std::fabs(fake::last.dt - c.dt) <= 1e-9f && std::fabs(fake::last.tau_rc - c.tau_rc) <= 1e-9f &&
              std::fabs(fake::last.tau_ref - c.tau_ref) <= 1e-9f && std::fabs(fake::last.tau_syn - c.syn_tau) <= 1e-9f,
          "constants in the registers differ from the model's");

    // the same network without fusion
    for (int j = 0; j < kNumDeviceCases; ++j) {
      const std::string plain = std::string("fused_") + kDeviceCases[j].name;
      if (plain != c.name) continue;
      std::vector<float> un;
      if (!Replay(kDeviceCases[j], kUnfused, &un)) { CHECK(false, "unfused replay failed"); continue; }
      float e_un = MaxDiff(un, c.expected), e_fu = 0;
      for (size_t k = 0; k < un.size(); ++k) e_fu = std::fmax(e_fu, std::fabs(un[k] - sw[k]));
      std::printf("  unfused (4 stock ops) vs Nengo = %.3e, fused software vs unfused = %.3e\n", e_un, e_fu);
      CHECK(e_un <= c.tolerance, "unfused model is off by %.3e", e_un);
      CHECK(e_fu <= c.tolerance, "fused and unfused differ by %.3e", e_fu);
    }
  }

  // negative control: a faulty core must be caught by the very same comparison
  {
    const DeviceCase& c = kFusedCases[0];
    std::vector<float> hw;
    fake::handles.clear();
    fake::fault = 5e-3f;
    const bool ok = Replay(c, kHardware, &hw);
    fake::fault = 0.0f;
    const float e = ok ? MaxDiff(hw, c.expected) : 0;
    std::printf("\nnegative control (core adds 5e-3): max |hardware - Nengo| = %.3e -> %s\n", e,
                e > c.tolerance ? "caught" : "NOT CAUGHT");
    CHECK(e > c.tolerance, "a faulty core was not detected: the comparison cannot fail");
  }

  std::printf("\nRESULT: %s (%d failed checks)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
  return g_failures == 0 ? 0 : 1;
}
