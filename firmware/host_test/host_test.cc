// Kernel-level test, run on a normal computer: replays Nengo's own per-step signals through the
// exact code the device runs (snn_math.h) and compares against what Nengo produced.
//
//   1. parsing   the real custom_options bytes from the converter's .tflite, plus malformed ones
//   2. LIF       Nengo's neuron input current -> our spike train (must match spike for spike)
//   3. synapse   Nengo's decoded signal       -> our filtered output
//   4. chain     input current -> LIF -> decode -> synapse -> Nengo's filtered output
//
// Inputs come from `python src/make_reference_data.py` (firmware/generated/).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

#include "flatbuffers/flexbuffers.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "kernel_cases.h"
#include "snn_math.h"
#include "device_cases.h"

static int g_failures = 0;

#define CHECK(cond, ...)             \
  do {                               \
    if (!(cond)) {                   \
      ++g_failures;                  \
      std::printf("  FAIL: ");       \
      std::printf(__VA_ARGS__);      \
      std::printf("\n");             \
    }                                \
  } while (0)

static bool Near(float a, float b, float rel) {
  return std::fabs(a - b) <= rel * std::fabs(b);
}

// ---------------------------------------------------------------- 1. parsing
static const uint8_t* FindCustomOptions(const unsigned char* model_bytes, const char* op_name,
                                        size_t* len) {
  const tflite::Model* model = tflite::GetModel(model_bytes);
  const tflite::SubGraph* sg = model->subgraphs()->Get(0);
  for (const tflite::Operator* op : *sg->operators()) {
    const tflite::OperatorCode* code = model->operator_codes()->Get(op->opcode_index());
    if (code->custom_code() != nullptr && std::strcmp(code->custom_code()->c_str(), op_name) == 0) {
      *len = op->custom_options()->size();
      return op->custom_options()->data();
    }
  }
  return nullptr;
}

static std::vector<uint8_t> MakeMap(std::initializer_list<std::pair<const char*, float>> entries) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() {
    for (const auto& e : entries) fbb.Float(e.first, e.second);
  });
  fbb.Finish();
  return fbb.GetBuffer();
}

static bool LifOk(const std::vector<uint8_t>& b) {
  snn::LifParams p;
  return snn::ParseLifOptions(b.data(), b.size(), &p);
}

static bool SynOk(const std::vector<uint8_t>& b) {
  snn::SynapseParams p;
  return snn::ParseSynapseOptions(b.data(), b.size(), &p);
}

// The real custom_options bytes of every deployed model must parse to exactly what Nengo used.
static void TestDeployedModelOptions(const DeviceCase& c) {
  std::printf("  model %s\n", c.name);
  size_t len = 0;
  const uint8_t* lif_bytes = FindCustomOptions(c.model, "LIFSpikeLayer", &len);
  CHECK(lif_bytes != nullptr, "no LIFSpikeLayer op in the model");
  snn::LifParams lif = {};
  CHECK(snn::ParseLifOptions(lif_bytes, len, &lif), "real LIF custom_options rejected");
  CHECK(Near(lif.tau_rc, c.tau_rc, 1e-6f) && Near(lif.tau_ref, c.tau_ref, 1e-6f) &&
            Near(lif.v_threshold, c.v_threshold, 1e-6f) && Near(lif.dt, c.dt, 1e-6f),
        "real LIF custom_options parsed wrong: %g %g %g %g", lif.tau_rc, lif.tau_ref,
        lif.v_threshold, lif.dt);

  const uint8_t* syn_bytes = FindCustomOptions(c.model, "HardwareSynapseLayer", &len);
  CHECK(syn_bytes != nullptr, "no HardwareSynapseLayer op in the model");
  snn::SynapseParams syn = {};
  CHECK(snn::ParseSynapseOptions(syn_bytes, len, &syn), "real synapse custom_options rejected");
  CHECK(Near(syn.tau, c.syn_tau, 1e-6f) && Near(syn.dt, c.dt, 1e-6f),
        "real synapse custom_options parsed wrong: %g %g", syn.tau, syn.dt);
}

static void TestParsing() {
  std::printf("parsing\n");
  for (int i = 0; i < kNumDeviceCases; ++i) TestDeployedModelOptions(kDeviceCases[i]);

  const auto good_lif = MakeMap({{"tau_rc", 0.02f}, {"tau_ref", 0.002f}, {"v_threshold", 1.0f},
                                 {"dt", 0.001f}});
  CHECK(LifOk(good_lif), "valid LIF map rejected");
  CHECK(!LifOk(MakeMap({{"tau_rc", 0.02f}, {"tau_ref", 0.002f}, {"dt", 0.001f}})),
        "accepted a map missing v_threshold");
  CHECK(!LifOk(MakeMap({{"tau_rc", 0.0f}, {"tau_ref", 0.002f}, {"v_threshold", 1.0f},
                        {"dt", 0.001f}})), "accepted tau_rc = 0");
  CHECK(!LifOk(MakeMap({{"tau_rc", 0.02f}, {"tau_ref", -1.0f}, {"v_threshold", 1.0f},
                        {"dt", 0.001f}})), "accepted negative tau_ref");
  CHECK(!LifOk(MakeMap({{"tau_rc", 0.02f}, {"tau_ref", 0.002f}, {"v_threshold", 1.0f},
                        {"dt", 0.0f}})), "accepted dt = 0");
  CHECK(!LifOk(MakeMap({{"tau_rc", 0.02f}, {"tau_ref", 0.002f}, {"v_threshold", NAN},
                        {"dt", 0.001f}})), "accepted NaN v_threshold");
  CHECK(SynOk(MakeMap({{"tau", 0.01f}, {"dt", 0.001f}})), "valid synapse map rejected");
  CHECK(!SynOk(MakeMap({{"tau", 0.0f}, {"dt", 0.001f}})), "accepted tau = 0");
  CHECK(!SynOk(MakeMap({{"tau", 0.01f}})), "accepted a synapse map missing dt");

  snn::LifParams p;
  CHECK(!snn::ParseLifOptions(nullptr, 0, &p), "accepted a null buffer");
  const uint8_t junk[1] = {0};
  CHECK(!snn::ParseLifOptions(junk, 0, &p), "accepted an empty buffer");
  flexbuffers::Builder vec;
  vec.Vector([&]() { vec.Float(1.0f); });
  vec.Finish();
  CHECK(!snn::ParseLifOptions(vec.GetBuffer().data(), vec.GetBuffer().size(), &p),
        "accepted a root that is not a map");
}

// ---------------------------------------------------------------- 2-4. kernels vs Nengo
static void TestCase(const KernelCase& c) {
  const int n = c.n, d = c.dims;
  const snn::LifParams lp = {c.tau_rc, c.tau_ref, 1.0f, c.dt};
  const snn::SynapseCoeffs sc = snn::MakeSynapseCoeffs({c.syn_tau, c.dt});

  // 2. LIF stage, fed Nengo's own input current
  std::vector<float> v(n, 0.f), r(n, 0.f), sp(n);
  int flips = 0, spikes = 0;
  float amp_rel = 0.f;
  for (int k = 0; k < c.steps; ++k) {
    snn::LifStep(lp, n, &c.J[k * n], v.data(), r.data(), sp.data());
    for (int i = 0; i < n; ++i) {
      const float ref = c.spikes[k * n + i];
      flips += (sp[i] > 0.f) != (ref > 0.f);
      if (ref > 0.f) {
        ++spikes;
        if (sp[i] > 0.f) amp_rel = std::fmax(amp_rel, std::fabs(sp[i] - ref) / ref);
      }
    }
  }
  CHECK(flips == 0, "%s: LIF spike train differs from Nengo in %d places", c.name, flips);
  CHECK(amp_rel < 1e-5f, "%s: spike amplitude off by %g (relative)", c.name, amp_rel);

  // 3. synapse stage, fed Nengo's own decoded signal
  std::vector<float> state(d, 0.f), out(d);
  float syn_err = 0.f;
  for (int k = 0; k < c.steps; ++k) {
    snn::SynapseStep(sc, d, &c.dec[k * d], state.data(), out.data());
    for (int j = 0; j < d; ++j) syn_err = std::fmax(syn_err, std::fabs(out[j] - c.out[k * d + j]));
  }
  CHECK(syn_err < 1e-5f, "%s: synapse output differs from Nengo by %g", c.name, syn_err);

  // 4. the whole chain, nothing but the neuron input current taken from Nengo
  std::fill(v.begin(), v.end(), 0.f);
  std::fill(r.begin(), r.end(), 0.f);
  std::fill(state.begin(), state.end(), 0.f);
  std::vector<float> dec(d);
  int chain_flips = 0;
  float chain_err = 0.f;
  for (int k = 0; k < c.steps; ++k) {
    snn::LifStep(lp, n, &c.J[k * n], v.data(), r.data(), sp.data());
    for (int i = 0; i < n; ++i) chain_flips += (sp[i] > 0.f) != (c.spikes[k * n + i] > 0.f);
    for (int j = 0; j < d; ++j) {
      float acc = 0.f;
      for (int i = 0; i < n; ++i) acc += sp[i] * c.W[i * d + j];
      dec[j] = acc;
    }
    snn::SynapseStep(sc, d, dec.data(), state.data(), out.data());
    for (int j = 0; j < d; ++j) chain_err = std::fmax(chain_err, std::fabs(out[j] - c.out[k * d + j]));
  }
  CHECK(chain_flips == 0, "%s: chain spike train differs from Nengo in %d places", c.name,
        chain_flips);
  CHECK(chain_err < 1e-4f, "%s: chain output differs from Nengo by %g", c.name, chain_err);

  std::printf("%-8s n=%-3d dims=%d dt=%-6g steps=%-4d spikes=%-5d | LIF flips %d  synapse err %.1e  "
              "chain flips %d  chain err %.1e\n",
              c.name, n, d, c.dt, c.steps, spikes, flips, syn_err, chain_flips, chain_err);
}

int main() {
  TestParsing();
  std::printf("kernels vs Nengo\n");
  for (int i = 0; i < kNumCases; ++i) TestCase(kCases[i]);
  std::printf("\nHOST TEST: %s (%d failed check%s)\n", g_failures == 0 ? "PASS" : "FAIL",
              g_failures, g_failures == 1 ? "" : "s");
  return g_failures == 0 ? 0 : 1;
}
