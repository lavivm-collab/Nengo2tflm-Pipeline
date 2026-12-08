// Networks with loops on the host: the converter's .tflite -> the REAL TFLM interpreter -> our kernels, with the loop
// values held in TFLM's built-in resource variables. Data from src/make_loop_reference_data.py.
//
//   loop_host_test <dir> [--long]
//
// Per network:
//   a. the converted model against Nengo, step by step (every ensemble's spikes and the output)
//   b. a second, fresh interpreter gives bit-identical results (nothing leaks between runs)
//   c. negative control: the same network with the loop weights zeroed MUST differ clearly
//   d. fused model (software kernel): output against Nengo
//   e. where the fused model has exactly one fused ensemble: the hardware kernel, on the model of the AXI-Lite slave
//      running the real HLS core (borrowed from accel_host_test.cc), must be bit-identical to the software kernel
//
// PASS CRITERION (provisional, for review). A recurrent network feeds float32 rounding back into itself, so spike-for-
// spike equality with float64 Nengo cannot be required for a whole run. A network passes if
//   - all spikes equal Nengo's for the first kExactSteps timesteps,
//   - the output stays within kOutTol of Nengo's over the whole run,
//   - b, c and e hold, and the fused output is within kOutTol of Nengo's.
// The first mismatching step and the worst error are always printed, whatever the verdict.
//
// --long skips b..e and prints the output error in ten consecutive windows of the run (does the drift grow?).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_resource_variable.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "snn_kernels.h"

static const int kExactSteps = 200;
static const double kOutTol = 0.1;

namespace fake {       // the model of the core, defined in accel_host_test.cc
extern int starts;
extern std::vector<const void*> handles;
}

struct Net {
  int steps = 0, dims = 0, variables = 0;
  std::vector<int> n;                          // neurons per ensemble
  std::vector<float> in, out;
  std::vector<std::vector<float>> spikes;
};

struct Run {
  bool ok = false;
  std::vector<float> y;                        // steps x dims
  std::vector<std::vector<float>> s;           // per ensemble, steps x n (empty for fused models)
  unsigned arena = 0;
};

static std::vector<uint8_t> ReadFile(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { std::printf("cannot open %s\n", path.c_str()); std::exit(2); }
  std::fseek(f, 0, SEEK_END);
  const long size = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> data(size);
  if (std::fread(data.data(), 1, size, f) != static_cast<size_t>(size)) std::exit(2);
  std::fclose(f);
  return data;
}

static Net ReadNet(const std::string& path) {
  const std::vector<uint8_t> raw = ReadFile(path);
  size_t at = 0;
  auto take = [&](void* to, size_t bytes) { std::memcpy(to, raw.data() + at, bytes); at += bytes; };
  Net net;
  int32_t head[3];
  take(head, sizeof(head));
  net.steps = head[0];
  net.dims = head[1];
  net.n.resize(head[2]);
  for (int& n : net.n) { int32_t v; take(&v, 4); n = v; }
  int32_t vars;
  take(&vars, 4);
  net.variables = vars;
  auto floats = [&](std::vector<float>& v, size_t count) { v.resize(count); take(v.data(), count * 4); };
  floats(net.in, size_t(net.steps) * net.dims);
  floats(net.out, size_t(net.steps) * net.dims);
  net.spikes.resize(net.n.size());
  for (size_t e = 0; e < net.n.size(); ++e) floats(net.spikes[e], size_t(net.steps) * net.n[e]);
  return net;
}

alignas(16) static uint8_t arena[256 * 1024];

// hardware: use the accelerator kernel for LIFEnsembleAccel ops
static Run Replay(const Net& net, const std::vector<uint8_t>& blob, bool hardware) {
  Run run;
  tflite::MicroMutableOpResolver<10> resolver;
  resolver.AddFullyConnected();
  resolver.AddCustom("LIFSpikeLayer", tflite::ops::micro::Register_LIFSpikeLayer());
  resolver.AddCustom("HardwareSynapseLayer", tflite::ops::micro::Register_HardwareSynapseLayer());
  resolver.AddCustom("LIFEnsembleAccel", hardware ? tflite::ops::micro::Register_LIFEnsembleAccel()
                                                  : tflite::ops::micro::Register_LIFEnsembleSoftware());
  resolver.AddAdd();
  resolver.AddMul();
  resolver.AddCallOnce();                      // the four operators behind the loop variables
  resolver.AddVarHandle();
  resolver.AddReadVariable();
  resolver.AddAssignVariable();

  tflite::MicroAllocator* allocator = tflite::MicroAllocator::Create(arena, sizeof(arena));
  tflite::MicroResourceVariables* variables = tflite::MicroResourceVariables::Create(allocator, 8);
  tflite::MicroInterpreter interp(tflite::GetModel(blob.data()), resolver, allocator, variables);
  if (interp.AllocateTensors() != kTfLiteOk) return run;

  // outputs are told apart by size (the generator makes sizes distinct)
  TfLiteTensor* y = nullptr;
  std::vector<TfLiteTensor*> spikes(net.n.size(), nullptr);
  for (size_t i = 0; i < interp.outputs_size(); ++i) {
    TfLiteTensor* t = interp.output(i);
    const int size = static_cast<int>(t->bytes / sizeof(float));
    if (size == net.dims) y = t;
    for (size_t e = 0; e < net.n.size(); ++e)
      if (size == net.n[e]) spikes[e] = t;
  }
  if (!y) return run;
  const bool have_spikes = interp.outputs_size() > 1;

  run.y.resize(size_t(net.steps) * net.dims);
  run.s.resize(net.n.size());
  if (have_spikes)
    for (size_t e = 0; e < net.n.size(); ++e) run.s[e].resize(size_t(net.steps) * net.n[e]);
  TfLiteTensor* in = interp.input(0);
  for (int k = 0; k < net.steps; ++k) {
    std::memcpy(in->data.f, &net.in[size_t(k) * net.dims], net.dims * sizeof(float));
    if (interp.Invoke() != kTfLiteOk) return run;
    std::memcpy(&run.y[size_t(k) * net.dims], y->data.f, net.dims * sizeof(float));
    if (have_spikes)
      for (size_t e = 0; e < net.n.size(); ++e)
        std::memcpy(&run.s[e][size_t(k) * net.n[e]], spikes[e]->data.f, net.n[e] * sizeof(float));
  }
  run.arena = static_cast<unsigned>(interp.arena_used_bytes());
  run.ok = true;
  return run;
}

struct Score { long mismatches = 0, spikes = 0; int first = -1; double out_err = 0; };

static Score Compare(const Net& net, const Run& run, int from, int to) {
  Score s;
  for (int k = from; k < to; ++k) {
    for (size_t e = 0; e < net.n.size() && !run.s[e].empty(); ++e) {
      for (int i = 0; i < net.n[e]; ++i) {
        const bool want = net.spikes[e][size_t(k) * net.n[e] + i] > 0.0f;
        const bool got = run.s[e][size_t(k) * net.n[e] + i] > 0.0f;
        s.spikes += want;
        if (want != got) {
          ++s.mismatches;
          if (s.first < 0) s.first = k;
        }
      }
    }
    for (int d = 0; d < net.dims; ++d) {
      const double err = std::fabs(run.y[size_t(k) * net.dims + d] - net.out[size_t(k) * net.dims + d]);
      if (!(err <= s.out_err)) s.out_err = err == err ? err : 1e30;
    }
  }
  return s;
}

static bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: %s <dir> [--long]\n", argv[0]); return 2; }
  const std::string dir = argv[1];
  const bool long_run = argc > 2 && std::string(argv[2]) == "--long";
  const char* names[] = {"self_integrator", "self_oscillator", "two_ensembles", "ring_of_three", "two_loops"};
  int failed = 0;
  for (const char* name : names) {
    const Net net = ReadNet(dir + "/" + name + ".bin");
    const std::vector<uint8_t> model = ReadFile(dir + "/" + name + ".tflite");
    const Run a = Replay(net, model, false);
    if (!a.ok) { std::printf("%s: the interpreter could not run the model -> FAIL\n", name); ++failed; continue; }
    const Score all = Compare(net, a, 0, net.steps);
    std::printf("\n=== %s: %d variable(s), %d steps, arena %u B\n", name, net.variables, net.steps, a.arena);
    std::printf("  a. vs Nengo: %ld of %ld spikes differ (first at step %d), worst output error %.3g\n",
                all.mismatches, all.spikes, all.first, all.out_err);
    if (long_run) {
      std::printf("  output error per tenth of the run:");
      for (int w = 0; w < 10; ++w)
        std::printf(" %.3f", Compare(net, a, net.steps / 10 * w, net.steps / 10 * (w + 1)).out_err);
      std::printf("\n");
      // both outputs through the same extra 100 ms lowpass (dt = 1 ms): what is left is not spike-timing noise
      const double b = -std::expm1(-0.001 / 0.1);
      std::vector<double> ours(net.dims, 0), theirs(net.dims, 0);
      double smoothed = 0;
      for (int k = 0; k < net.steps; ++k)
        for (int d = 0; d < net.dims; ++d) {
          ours[d] += b * (a.y[size_t(k) * net.dims + d] - ours[d]);
          theirs[d] += b * (net.out[size_t(k) * net.dims + d] - theirs[d]);
          smoothed = std::fmax(smoothed, std::fabs(ours[d] - theirs[d]));
        }
      std::printf("  worst difference after 100 ms smoothing of both: %.3f\n", smoothed);
      continue;
    }
    const Score early = Compare(net, a, 0, kExactSteps);
    const bool exact_start = early.mismatches == 0;
    const bool close = all.out_err <= kOutTol;

    const Run again = Replay(net, model, false);
    bool repeat = again.ok && SameBits(a.y, again.y);
    for (size_t e = 0; e < net.n.size(); ++e) repeat = repeat && SameBits(a.s[e], again.s[e]);
    std::printf("  b. fresh interpreter gives identical bits: %s\n", repeat ? "yes" : "NO");

    const Run open = Replay(net, ReadFile(dir + "/" + name + "_open.tflite"), false);
    const Score broken = open.ok ? Compare(net, open, 0, net.steps) : Score();
    const bool detected = open.ok && (broken.out_err > kOutTol || broken.mismatches > 10 * all.mismatches + 100);
    std::printf("  c. loop weights zeroed: %ld spikes differ, worst output error %.3g -> %s\n", broken.mismatches,
                broken.out_err, detected ? "detected" : "NOT DETECTED");

    const std::vector<uint8_t> fused_model = ReadFile(dir + "/" + name + "_fused.tflite");
    const Run fused = Replay(net, fused_model, false);
    const Score f = fused.ok ? Compare(net, fused, 0, net.steps) : Score();
    const bool fused_ok = fused.ok && f.out_err <= kOutTol;
    std::printf("  d. fused model, software kernel: worst output error %.3g -> %s\n", f.out_err,
                fused_ok ? "ok" : "FAIL");

    bool hw_ok = true;
    fake::handles.clear();
    const int starts0 = fake::starts;
    const Run hw = Replay(net, fused_model, true);
    if (!hw.ok) {
      std::printf("  e. accelerator: the model was refused (more than one fused ensemble, or a size the core lacks)\n");
    } else if (fake::starts == starts0) {
      std::printf("  e. accelerator: nothing to accelerate (no ensemble in this model qualifies for fusion)\n");
    } else {
      hw_ok = SameBits(hw.y, fused.y);
      std::printf("  e. one ensemble on the (simulated) core, %d starts: output %s the software kernel's\n",
                  fake::starts - starts0, hw_ok ? "bit-identical to" : "DIFFERS FROM");
      if (!hw_ok && hw.y.size() == fused.y.size()) {
        long differ = 0;
        int first = -1;
        double worst = 0;
        for (size_t i = 0; i < hw.y.size(); ++i) {
          if (std::memcmp(&hw.y[i], &fused.y[i], sizeof(float)) == 0) continue;
          ++differ;
          if (first < 0) first = static_cast<int>(i / net.dims);
          worst = std::fmax(worst, std::fabs(hw.y[i] - fused.y[i]));
        }
        const Score h = Compare(net, hw, 0, net.steps);
        std::printf("     %ld of %zu output values differ, first at step %d, largest difference %.3g; core vs Nengo: %.3g\n",
                    differ, hw.y.size(), first, worst, h.out_err);
        for (int k = first; k >= 0 && k < first + 4 && k < net.steps; ++k)
          std::printf("     step %d: software %.9g  core %.9g\n", k, fused.y[size_t(k) * net.dims], hw.y[size_t(k) * net.dims]);
      }
    }

    const bool pass = exact_start && close && repeat && detected && fused_ok && hw_ok;
    std::printf("  %s: %s (first %d steps spike-exact: %s, output within %.2g: %s)\n", name, pass ? "PASS" : "FAIL",
                kExactSteps, exact_start ? "yes" : "no", kOutTol, close ? "yes" : "no");
    failed += !pass;
  }
  if (!long_run) std::printf("\nLOOP HOST TEST: %s (%d failed networks)\n", failed ? "FAIL" : "PASS", failed);
  return failed ? 1 : 0;
}
