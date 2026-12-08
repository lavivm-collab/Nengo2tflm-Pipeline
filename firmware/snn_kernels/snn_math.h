// The arithmetic of the two custom ops, with no TFLM dependency, so the same code runs inside the
// TFLM kernels on the device and inside the host test (firmware/host_test).
//
// LifStep reproduces nengo.LIF.step (nengo 4.1: amplitude 1, min_voltage 0) and SynapseStep the
// zero-order-hold Lowpass synapse, including Nengo's one-timestep delay. Both are checked against
// real Nengo runs by src/make_reference_data.py and firmware/host_test.
#ifndef SNN_MATH_H_
#define SNN_MATH_H_

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "flatbuffers/flexbuffers.h"

namespace snn {

struct LifParams {
  float tau_rc;
  float tau_ref;
  float v_threshold;
  float dt;
};

struct SynapseParams {
  float tau;
  float dt;
};

// y[n] = a * y[n-1] + b * x[n], with b = 1 - exp(-dt / tau)
struct SynapseCoeffs {
  float a;
  float b;
};

namespace internal {

// Reads one numeric entry of the custom_options FlexBuffer map; false if absent or not a number.
inline bool ReadFloat(const flexbuffers::Map& map, const char* key, float* out) {
  const flexbuffers::Reference ref = map[key];
  if (!ref.IsNumeric()) return false;
  *out = ref.AsFloat();
  return true;
}

inline bool OpenMap(const uint8_t* buf, size_t len, flexbuffers::Map* map) {
  if (buf == nullptr || len == 0) return false;
  const flexbuffers::Reference root = flexbuffers::GetRoot(buf, len);
  if (!root.IsMap()) return false;
  *map = root.AsMap();
  return true;
}

}  // namespace internal

// custom_options -> LifParams. False if the buffer is not a map holding every key as a number,
// or a value is out of its valid range.
inline bool ParseLifOptions(const uint8_t* buf, size_t len, LifParams* p) {
  flexbuffers::Map map = flexbuffers::Map::EmptyMap();
  if (!internal::OpenMap(buf, len, &map)) return false;
  if (!internal::ReadFloat(map, "tau_rc", &p->tau_rc) ||
      !internal::ReadFloat(map, "tau_ref", &p->tau_ref) ||
      !internal::ReadFloat(map, "v_threshold", &p->v_threshold) ||
      !internal::ReadFloat(map, "dt", &p->dt)) {
    return false;
  }
  // the v_threshold range test also rejects NaN and infinity
  return p->tau_rc > 0.0f && p->tau_ref >= 0.0f && p->dt > 0.0f &&
         p->v_threshold > -1e30f && p->v_threshold < 1e30f;
}

inline bool ParseSynapseOptions(const uint8_t* buf, size_t len, SynapseParams* p) {
  flexbuffers::Map map = flexbuffers::Map::EmptyMap();
  if (!internal::OpenMap(buf, len, &map)) return false;
  if (!internal::ReadFloat(map, "tau", &p->tau) || !internal::ReadFloat(map, "dt", &p->dt)) {
    return false;
  }
  return p->tau > 0.0f && p->dt > 0.0f;
}

// The constants of a fused ensemble op (LIFEnsembleAccel): the LIF constants plus the synapse time constant.
struct EnsembleParams {
  float tau_rc;
  float tau_ref;
  float v_threshold;
  float dt;
  float tau;       // synapse
};

inline bool ParseEnsembleOptions(const uint8_t* buf, size_t len, EnsembleParams* p) {
  flexbuffers::Map map = flexbuffers::Map::EmptyMap();
  if (!internal::OpenMap(buf, len, &map)) return false;
  if (!internal::ReadFloat(map, "tau_rc", &p->tau_rc) || !internal::ReadFloat(map, "tau_ref", &p->tau_ref) ||
      !internal::ReadFloat(map, "v_threshold", &p->v_threshold) || !internal::ReadFloat(map, "dt", &p->dt) ||
      !internal::ReadFloat(map, "tau", &p->tau)) {
    return false;
  }
  return p->tau_rc > 0.0f && p->tau_ref >= 0.0f && p->dt > 0.0f && p->tau > 0.0f &&
         p->v_threshold > -1e30f && p->v_threshold < 1e30f;
}

// One timestep of n independent LIF neurons. `J` is the input current, `voltage` and
// `refractory_time` the persistent per-neuron state (start at zero), `spikes_out` receives
// amplitude/dt on a spike and 0 otherwise - the units the decoders were solved against.
inline void LifStep(const LifParams& p, int n, const float* J, float* voltage,
                    float* refractory_time, float* spikes_out, bool core_arithmetic = false) {
  const float spike_value = 1.0f / p.dt;
  // Nengo divides by tau_rc; the accelerator core multiplies by a precomputed 1/tau_rc. The results can differ in the
  // last bit, which a recurrent network amplifies into different spikes, so the software twin of the core does as the core.
  const float inv_tau_rc = 1.0f / p.tau_rc;
  for (int i = 0; i < n; ++i) {
    float refractory = refractory_time[i] - p.dt;
    // a refractory period ending mid-step leaves the neuron only part of this step to integrate
    float delta_t = p.dt - refractory;
    delta_t = delta_t < 0.0f ? 0.0f : (delta_t > p.dt ? p.dt : delta_t);

    float v = voltage[i];
    v -= (J[i] - v) * expm1f(core_arithmetic ? -delta_t * inv_tau_rc : -delta_t / p.tau_rc);

    const bool spiked = v > p.v_threshold;
    spikes_out[i] = spiked ? spike_value : 0.0f;
    if (spiked) {
      // the moment within this step the voltage crossed threshold: the refractory period
      // only counts from then, so part of this step already counts toward it
      const float t_spike =
          p.dt + p.tau_rc * log1pf(-(v - p.v_threshold) / (J[i] - p.v_threshold));
      v = 0.0f;
      refractory = p.tau_ref + t_spike;
    } else if (v < 0.0f) {
      v = 0.0f;
    }
    voltage[i] = v;
    refractory_time[i] = refractory;
  }
}

inline SynapseCoeffs MakeSynapseCoeffs(const SynapseParams& p) {
  SynapseCoeffs c;
  c.b = -expm1f(-p.dt / p.tau);
  c.a = 1.0f - c.b;
  return c;
}

// One timestep of n independent lowpass filters. Like Nengo's synapse, the output is the state
// as it was BEFORE absorbing this step's input (a one-timestep delay).
inline void SynapseStep(const SynapseCoeffs& c, int n, const float* in, float* state,
                        float* out) {
  for (int i = 0; i < n; ++i) {
    out[i] = state[i];
    state[i] = c.a * state[i] + c.b * in[i];
  }
}

}  // namespace snn

#endif  // SNN_MATH_H_
