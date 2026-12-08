// TFLM kernel for the fused op LIFEnsembleAccel: one whole Nengo ensemble per call.
//
//   inputs : 0 x [1, dims]            the ensemble's input value
//            1 encoders [n, dims]     scaled encoders (neuron gain already folded in)
//            2 bias [n]
//            3 decoders [dims, n]
//   output : 0 y [1, dims]            the synapse-filtered decoded value
//   custom_options (FlexBuffer): tau_rc, tau_ref, v_threshold, dt, tau
//
// One call = one simulation timestep: encode (J = bias + E x), LIF update of n neurons, decode (D . spikes), synapse.
// This is exactly what the LIF accelerator core computes in one start/done cycle, so there are two backends behind one
// kernel:
//   * hardware (SNN_WITH_ACCEL_HW): hands the core the addresses of the weights, writes x, starts it, reads y back;
//   * software: the same arithmetic in plain C++ (snn_math.h), in the order the core uses; runs on any CPU.
// Register_LIFEnsembleAccel() is the hardware kernel, Register_LIFEnsembleSoftware() the software one; a model
// registered with either under the name "LIFEnsembleAccel" gives the same output to float32 rounding.
#include <math.h>
#include <string.h>

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

#include "snn_kernels.h"
#include "snn_math.h"

#ifdef SNN_WITH_ACCEL_HW
#include "accel_bus.h"
#include "lif_accel_regs.h"   // register offsets, generated from the IP's driver header (firmware/accel/make_regs_header.py)
#endif

namespace tflite {
namespace ops {
namespace micro {
namespace lif_ensemble {

struct OpData {
  snn::EnsembleParams params;
  int n;          // neurons
  int dims;
  float alpha;    // synapse: state += alpha * (input - state), alpha = 1 - exp(-dt / tau)
  // software backend state (persistent arena memory); all null for the hardware backend
  float* v;
  float* refractory;
  float* filtered;
  float* current;
  float* spikes;
  float* decoded;
  // hardware backend
  bool loaded;
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  OpData* data = static_cast<OpData*>(context->AllocatePersistentBuffer(context, sizeof(OpData)));
  if (data == nullptr) return nullptr;
  memset(data, 0, sizeof(OpData));
  if (!snn::ParseEnsembleOptions(reinterpret_cast<const uint8_t*>(buffer), length, &data->params)) {
    TF_LITE_KERNEL_LOG(context, "LIFEnsembleAccel: custom_options is missing or invalid "
                                "(need tau_rc, tau_ref, v_threshold, dt, tau)");
    return nullptr;
  }
  return data;
}

void Free(TfLiteContext* context, void* buffer) {}

// Shared by both backends: check the four inputs and the output, remember n and dims.
TfLiteStatus PrepareCommon(TfLiteContext* context, TfLiteNode* node, OpData** out) {
  TF_LITE_ENSURE(context, node->user_data != nullptr);  // Init rejected the options
  TF_LITE_ENSURE_EQ(context, node->inputs->size, 4);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 1);
  OpData* data = static_cast<OpData*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* t[5];
  for (int i = 0; i < 4; ++i) t[i] = micro_context->AllocateTempInputTensor(node, i);
  t[4] = micro_context->AllocateTempOutputTensor(node, 0);
  for (int i = 0; i < 5; ++i) {
    TF_LITE_ENSURE(context, t[i] != nullptr);
    TF_LITE_ENSURE_TYPES_EQ(context, t[i]->type, kTfLiteFloat32);
  }
  const TfLiteTensor *x = t[0], *enc = t[1], *bias = t[2], *dec = t[3], *y = t[4];
  TF_LITE_ENSURE_EQ(context, x->dims->size, 2);
  TF_LITE_ENSURE_EQ(context, x->dims->data[0], 1);
  const int dims = x->dims->data[1];
  TF_LITE_ENSURE_EQ(context, enc->dims->size, 2);
  const int n = enc->dims->data[0];
  TF_LITE_ENSURE_EQ(context, enc->dims->data[1], dims);
  TF_LITE_ENSURE_EQ(context, bias->dims->size, 1);
  TF_LITE_ENSURE_EQ(context, bias->dims->data[0], n);
  TF_LITE_ENSURE_EQ(context, dec->dims->size, 2);
  TF_LITE_ENSURE_EQ(context, dec->dims->data[0], dims);
  TF_LITE_ENSURE_EQ(context, dec->dims->data[1], n);
  // an output left unranked would be sized as one float by TFLM: refuse it instead of overrunning the buffer
  TF_LITE_ENSURE_EQ(context, y->bytes, static_cast<size_t>(dims) * sizeof(float));
  TF_LITE_ENSURE(context, n >= 1 && dims >= 1);
  data->n = n;
  data->dims = dims;
  data->alpha = -expm1f(-data->params.dt / data->params.tau);

  for (int i = 0; i < 5; ++i) micro_context->DeallocateTempTfLiteTensor(t[i]);
  *out = data;
  return kTfLiteOk;
}

// ----------------------------------------------------------------------------------------------- software backend
float* Persistent(TfLiteContext* context, int count) {
  float* p = static_cast<float*>(context->AllocatePersistentBuffer(context, count * sizeof(float)));
  if (p != nullptr) memset(p, 0, count * sizeof(float));
  return p;
}

TfLiteStatus PrepareSoftware(TfLiteContext* context, TfLiteNode* node) {
  OpData* d;
  TF_LITE_ENSURE_STATUS(PrepareCommon(context, node, &d));
  d->v = Persistent(context, d->n);
  d->refractory = Persistent(context, d->n);
  d->current = Persistent(context, d->n);
  d->spikes = Persistent(context, d->n);
  d->filtered = Persistent(context, d->dims);
  d->decoded = Persistent(context, d->dims);
  TF_LITE_ENSURE(context, d->v && d->refractory && d->current && d->spikes && d->filtered && d->decoded);
  return kTfLiteOk;
}

// The core's arithmetic, in the core's order: J = bias, += encoder * x per dimension; LIF; decoded[d] += decoder * spike
// neuron by neuron; output = state before the update, state += alpha * (decoded - state).
TfLiteStatus InvokeSoftware(TfLiteContext* context, TfLiteNode* node) {
  OpData* d = static_cast<OpData*>(node->user_data);
  const float* x = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalInput(context, node, 0));
  const float* enc = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalInput(context, node, 1));
  const float* bias = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalInput(context, node, 2));
  const float* dec = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalInput(context, node, 3));
  float* y = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalOutput(context, node, 0));

  for (int i = 0; i < d->n; ++i) {
    float j = bias[i];
    for (int k = 0; k < d->dims; ++k) j += enc[i * d->dims + k] * x[k];
    d->current[i] = j;
  }
  const snn::LifParams lif = {d->params.tau_rc, d->params.tau_ref, d->params.v_threshold, d->params.dt};
  snn::LifStep(lif, d->n, d->current, d->v, d->refractory, d->spikes, /*core_arithmetic=*/true);
  for (int k = 0; k < d->dims; ++k) d->decoded[k] = 0.0f;
  for (int i = 0; i < d->n; ++i) {
    for (int k = 0; k < d->dims; ++k) d->decoded[k] += dec[k * d->n + i] * d->spikes[i];
  }
  for (int k = 0; k < d->dims; ++k) {
    y[k] = d->filtered[k];
    d->filtered[k] += d->alpha * (d->decoded[k] - d->filtered[k]);
  }
  return kTfLiteOk;
}

// ----------------------------------------------------------------------------------------------- hardware backend
#ifdef SNN_WITH_ACCEL_HW

static inline void Wr(uint32_t off, uint32_t v) { SnnBusWrite(off, v); }
static inline uint32_t Rd(uint32_t off) { return SnnBusRead(off); }
static inline uint32_t Bits(float f) { uint32_t b; memcpy(&b, &f, sizeof(b)); return b; }
static inline float FromBits(uint32_t b) { float f; memcpy(&f, &b, sizeof(f)); return f; }
// a 64-bit pointer register is two 32-bit words, low then high; the MicroBlaze is 32-bit so the high word is 0
static inline void WrPtr(uint32_t off, const void* p) { Wr(off, SnnBusAddress(p)); Wr(off + 4, 0); }

// The core is one piece of hardware with one set of neuron/synapse state. The ensemble that called it last owns it; a
// second ensemble in the same model would silently corrupt the first one's state, so that case is refused.
static const OpData* g_owner = nullptr;

TfLiteStatus PrepareHardware(TfLiteContext* context, TfLiteNode* node) {
  OpData* d;
  TF_LITE_ENSURE_STATUS(PrepareCommon(context, node, &d));
  if (d->n > ACCEL_DEPTH_SPIKES_OUT || d->dims > ACCEL_DEPTH_INPUT_VEC) {
    TF_LITE_KERNEL_LOG(context, "LIFEnsembleAccel: %d neurons x %d dims exceeds the core's capacity (%d x %d)", d->n,
                       d->dims, ACCEL_DEPTH_SPIKES_OUT, ACCEL_DEPTH_INPUT_VEC);
    return kTfLiteError;
  }
  // the core compares the membrane voltage with a fixed threshold of 1 (Nengo's default)
  TF_LITE_ENSURE(context, d->params.v_threshold == 1.0f);
  d->loaded = false;
  return kTfLiteOk;
}

static void ZeroWindow(uint32_t base, int words) {
  for (int i = 0; i < words; ++i) Wr(base + 4 * i, 0);
}

// First call: tell the core where the weights are (it reads them itself, over its AXI master), set the constants, start
// from zero state and make its first start load everything (reload = 1).
static TfLiteStatus LoadCore(TfLiteContext* context, OpData* d, const float* enc, const float* bias, const float* dec) {
  // the core's AXI master reads 32-bit words: a weight tensor that does not start on a word boundary would be read wrong
  if ((reinterpret_cast<uintptr_t>(enc) | reinterpret_cast<uintptr_t>(dec) | reinterpret_cast<uintptr_t>(bias)) & 3u) {
    TF_LITE_KERNEL_LOG(context, "LIFEnsembleAccel: a weight tensor is not 4-byte aligned");
    return kTfLiteError;
  }
  WrPtr(ACCEL_ADDR_ENCODERS_ADDR_DATA, enc);
  WrPtr(ACCEL_ADDR_DECODERS_ADDR_DATA, dec);
  WrPtr(ACCEL_ADDR_DECODERS_FB_ADDR_DATA, dec);  // feedback is off; any valid address will do
  WrPtr(ACCEL_ADDR_BIAS_ADDR_DATA, bias);
  Wr(ACCEL_ADDR_N_NEURONS_DATA, static_cast<uint32_t>(d->n));
  Wr(ACCEL_ADDR_DIM_DATA, static_cast<uint32_t>(d->dims));
  Wr(ACCEL_ADDR_DT_DATA, Bits(d->params.dt));
  Wr(ACCEL_ADDR_TAU_RC_DATA, Bits(d->params.tau_rc));
  Wr(ACCEL_ADDR_TAU_REF_DATA, Bits(d->params.tau_ref));
  Wr(ACCEL_ADDR_MIN_VOLTAGE_DATA, Bits(0.0f));
  Wr(ACCEL_ADDR_TAU_SYNAPSE_DATA, Bits(d->params.tau));
  Wr(ACCEL_ADDR_PES_LEARN_DATA, 0);
  Wr(ACCEL_ADDR_LEARNING_RATE_DATA, 0);
  Wr(ACCEL_ADDR_PRE_SYNAPSE_DATA, 0);
  Wr(ACCEL_ADDR_FEEDBACK_DATA, 0);
  Wr(ACCEL_ADDR_FB_TRANSFORM_DATA, 0);
  Wr(ACCEL_ADDR_TAU_FB_DATA, 0);
  ZeroWindow(ACCEL_ADDR_PREVIOUS_VOLTAGE_BASE, ACCEL_DEPTH_PREVIOUS_VOLTAGE);
  ZeroWindow(ACCEL_ADDR_REFRACTORY_TIME_BASE, ACCEL_DEPTH_REFRACTORY_TIME);
  ZeroWindow(ACCEL_ADDR_FILTERED_BASE, ACCEL_DEPTH_FILTERED);
  Wr(ACCEL_ADDR_RELOAD_DATA, 1);
  d->loaded = true;
  g_owner = d;
  return kTfLiteOk;
}

TfLiteStatus InvokeHardware(TfLiteContext* context, TfLiteNode* node) {
  OpData* d = static_cast<OpData*>(node->user_data);
  const float* x = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalInput(context, node, 0));
  const float* enc = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalInput(context, node, 1));
  const float* bias = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalInput(context, node, 2));
  const float* dec = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalInput(context, node, 3));
  float* y = tflite::micro::GetTensorData<float>(tflite::micro::GetEvalOutput(context, node, 0));

  if (!d->loaded) {
    TF_LITE_ENSURE_STATUS(LoadCore(context, d, enc, bias, dec));
  } else if (g_owner != d) {
    TF_LITE_KERNEL_LOG(context, "LIFEnsembleAccel: the accelerator is shared by every call; only one accelerated "
                                "ensemble per model is supported");
    return kTfLiteError;
  }

  for (int k = 0; k < d->dims; ++k) Wr(ACCEL_ADDR_INPUT_VEC_BASE + 4 * k, Bits(x[k]));

  // ap_ctrl: bit 0 start, bit 1 done (clears when read), bit 2 idle
  uint32_t guard = 0;
  while (!(Rd(ACCEL_ADDR_AP_CTRL) & 4)) {
    if (++guard > 10000000u) { TF_LITE_KERNEL_LOG(context, "LIFEnsembleAccel: core never became idle"); return kTfLiteError; }
  }
  Wr(ACCEL_ADDR_AP_CTRL, 1);
  guard = 0;
  while (!(Rd(ACCEL_ADDR_AP_CTRL) & 2)) {
    if (++guard > 10000000u) { TF_LITE_KERNEL_LOG(context, "LIFEnsembleAccel: core never finished"); return kTfLiteError; }
  }
  Wr(ACCEL_ADDR_RELOAD_DATA, 0);   // only the first call after loading reloads the weights
  const int status = static_cast<int>(Rd(ACCEL_ADDR_STATUS_DATA));
  if (status != 0) {
    TF_LITE_KERNEL_LOG(context, "LIFEnsembleAccel: the core refused the sizes (status %d)", status);
    return kTfLiteError;
  }
  for (int k = 0; k < d->dims; ++k) y[k] = FromBits(Rd(ACCEL_ADDR_FILTERED_VEC_BASE + 4 * k));
  return kTfLiteOk;
}

#endif  // SNN_WITH_ACCEL_HW

}  // namespace lif_ensemble

TfLiteRegistration* Register_LIFEnsembleSoftware() {
  static TfLiteRegistration r = {lif_ensemble::Init, lif_ensemble::Free, lif_ensemble::PrepareSoftware,
                                 lif_ensemble::InvokeSoftware};
  return &r;
}

#ifdef SNN_WITH_ACCEL_HW
TfLiteRegistration* Register_LIFEnsembleAccel() {
  static TfLiteRegistration r = {lif_ensemble::Init, lif_ensemble::Free, lif_ensemble::PrepareHardware,
                                 lif_ensemble::InvokeHardware};
  return &r;
}
#endif

}  // namespace micro
}  // namespace ops
}  // namespace tflite
