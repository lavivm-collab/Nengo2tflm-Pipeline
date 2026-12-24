// Hybrid networks (TensorFlow layers + spiking ensembles) on the host: the converter's .tflite -> the REAL TFLM
// interpreter -> TFLM's kernels for the ordinary layers and ours for the spiking ones. The reference is NengoDL's own
// simulation of the same network. Data from src/make_hybrid_reference_data.py.
//
//   hybrid_host_test <dir>
//
// Per network: every ensemble's spikes and the output of the unfused model, and the output of the fused model, against
// NengoDL at every timestep. PASS = no spike differs and the outputs are within kOutTol.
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

static const double kOutTol = 1e-4;

typedef tflite::MicroMutableOpResolver<64> Resolver;
#include "hybrid_resolver.inc"      // AddBuiltins(): one line per built-in operator the models use (build script)

struct Net {
  int steps = 0, inputs = 0, outputs = 0;
  std::vector<int> n;
  std::vector<float> in, out;
  std::vector<std::vector<float>> spikes;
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
  int32_t head[4];
  take(head, sizeof(head));
  net.steps = head[0];
  net.inputs = head[1];
  net.outputs = head[2];
  net.n.resize(head[3]);
  for (int& n : net.n) { int32_t v; take(&v, 4); n = v; }
  auto floats = [&](std::vector<float>& v, size_t count) { v.resize(count); take(v.data(), count * 4); };
  floats(net.in, size_t(net.steps) * net.inputs);
  floats(net.out, size_t(net.steps) * net.outputs);
  net.spikes.resize(net.n.size());
  for (size_t e = 0; e < net.n.size(); ++e) floats(net.spikes[e], size_t(net.steps) * net.n[e]);
  return net;
}

alignas(16) static uint8_t arena[2 * 1024 * 1024];

struct Result {
  bool ran = false;
  long mismatches = 0, spikes = 0;
  double err = 0;
  unsigned arena = 0;
};

static Result Run(const Net& net, const std::vector<uint8_t>& blob, bool with_spikes) {
  Result r;
  Resolver resolver;
  resolver.AddCustom("LIFSpikeLayer", tflite::ops::micro::Register_LIFSpikeLayer());
  resolver.AddCustom("HardwareSynapseLayer", tflite::ops::micro::Register_HardwareSynapseLayer());
  resolver.AddCustom("LIFEnsembleAccel", tflite::ops::micro::Register_LIFEnsembleSoftware());
  AddBuiltins(resolver);
  tflite::MicroAllocator* allocator = tflite::MicroAllocator::Create(arena, sizeof(arena));
  tflite::MicroResourceVariables* variables = tflite::MicroResourceVariables::Create(allocator, 8);
  tflite::MicroInterpreter interp(tflite::GetModel(blob.data()), resolver, allocator, variables);
  if (interp.AllocateTensors() != kTfLiteOk) return r;
  TfLiteTensor* y = nullptr;
  std::vector<TfLiteTensor*> s(net.n.size(), nullptr);
  for (size_t i = 0; i < interp.outputs_size(); ++i) {
    TfLiteTensor* t = interp.output(i);
    const int size = static_cast<int>(t->bytes / sizeof(float));
    if (size == net.outputs) y = t;
    for (size_t e = 0; e < net.n.size(); ++e)
      if (size == net.n[e]) s[e] = t;
  }
  TfLiteTensor* in = interp.input(0);
  if (!y || in->bytes != net.inputs * sizeof(float)) return r;
  for (int k = 0; k < net.steps; ++k) {
    std::memcpy(in->data.f, &net.in[size_t(k) * net.inputs], net.inputs * sizeof(float));
    if (interp.Invoke() != kTfLiteOk) return r;
    for (int d = 0; d < net.outputs; ++d) {
      const double e = std::fabs(y->data.f[d] - net.out[size_t(k) * net.outputs + d]);
      if (!(e <= r.err)) r.err = e == e ? e : 1e30;
    }
    for (size_t e = 0; with_spikes && e < net.n.size(); ++e) {
      if (!s[e]) return r;
      for (int i = 0; i < net.n[e]; ++i) {
        const bool want = net.spikes[e][size_t(k) * net.n[e] + i] > 0;
        r.spikes += want;
        r.mismatches += want != (s[e]->data.f[i] > 0);
      }
    }
  }
  r.arena = static_cast<unsigned>(interp.arena_used_bytes());
  r.ran = true;
  return r;
}

int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: %s <dir>\n", argv[0]); return 2; }
  const std::string dir = argv[1];
  const std::vector<uint8_t> list = ReadFile(dir + "/cases.txt");
  std::vector<std::string> names(1);
  for (uint8_t c : list) {
    if (c == '\n') names.emplace_back();
    else if (c != '\r') names.back() += static_cast<char>(c);
  }
  int failed = 0, total = 0;
  std::printf("%-26s %7s %10s %10s %12s %8s  %s\n", "network", "spikes", "mismatches", "out error", "fused error",
              "arena B", "verdict");
  for (const std::string& name : names) {
    if (name.empty()) continue;
    ++total;
    std::fflush(stdout);
    const Net net = ReadNet(dir + "/" + name + ".bin");
    const Result a = Run(net, ReadFile(dir + "/" + name + ".tflite"), true);
    const Result f = Run(net, ReadFile(dir + "/" + name + "_fused.tflite"), false);
    const bool pass = a.ran && f.ran && a.mismatches == 0 && a.err <= kOutTol && f.err <= kOutTol;
    failed += !pass;
    if (!a.ran || !f.ran)
      std::printf("%-26s could not run: %s%s\n", name.c_str(), a.ran ? "" : "plain model ", f.ran ? "" : "fused model");
    else
      std::printf("%-26s %7ld %10ld %10.2e %12.2e %8u  %s\n", name.c_str(), a.spikes, a.mismatches, a.err, f.err, a.arena,
                  pass ? "PASS" : "FAIL");
  }
  std::printf("\nHYBRID HOST TEST: %d of %d networks pass\n", total - failed, total);
  return failed ? 1 : 0;
}
