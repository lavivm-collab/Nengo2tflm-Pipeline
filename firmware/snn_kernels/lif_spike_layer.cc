#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

#include "snn_kernels.h"
#include "snn_math.h"

namespace tflite {
namespace ops {
namespace micro {
namespace lif_spike {

// Everything the op remembers between timesteps lives in the TFLM arena as persistent memory.
struct OpData {
  snn::LifParams params;
  float* voltage;
  float* refractory_time;
  int num_neurons;
};

// Runs once at AllocateTensors(). `buffer` is the op's custom_options FlexBuffer, which carries
// the constants the converter took from the Nengo model.
void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  OpData* data =
      static_cast<OpData*>(context->AllocatePersistentBuffer(context, sizeof(OpData)));
  if (data == nullptr) return nullptr;
  if (!snn::ParseLifOptions(reinterpret_cast<const uint8_t*>(buffer), length, &data->params)) {
    TF_LITE_KERNEL_LOG(context,
                       "LIFSpikeLayer: custom_options is missing or invalid "
                       "(need tau_rc, tau_ref, v_threshold, dt)");
    return nullptr;
  }
  data->voltage = nullptr;
  data->refractory_time = nullptr;
  data->num_neurons = 0;
  return data;
}

void Free(TfLiteContext* context, void* buffer) {}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE(context, node->user_data != nullptr);  // Init rejected the options
  TF_LITE_ENSURE_EQ(context, node->inputs->size, 1);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 1);

  MicroContext* micro_context = GetMicroContext(context);
  TfLiteTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  TfLiteTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  TF_LITE_ENSURE(context, input != nullptr && output != nullptr);
  TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteFloat32);
  TF_LITE_ENSURE_TYPES_EQ(context, output->type, kTfLiteFloat32);
  // The kernel writes one value per neuron. A model whose output tensor was left unranked is
  // sized by TFLM as a single float, so refuse it rather than overrun the buffer.
  TF_LITE_ENSURE_EQ(context, output->bytes, input->bytes);

  OpData* data = static_cast<OpData*>(node->user_data);
  data->num_neurons = static_cast<int>(input->bytes / sizeof(float));
  data->voltage = static_cast<float*>(
      context->AllocatePersistentBuffer(context, data->num_neurons * sizeof(float)));
  data->refractory_time = static_cast<float*>(
      context->AllocatePersistentBuffer(context, data->num_neurons * sizeof(float)));
  TF_LITE_ENSURE(context, data->voltage != nullptr && data->refractory_time != nullptr);
  for (int i = 0; i < data->num_neurons; ++i) {
    data->voltage[i] = 0.0f;
    data->refractory_time[i] = 0.0f;
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

// One call = one simulation timestep.
TfLiteStatus Invoke(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  OpData* data = static_cast<OpData*>(node->user_data);

  snn::LifStep(data->params, data->num_neurons, tflite::micro::GetTensorData<float>(input),
               data->voltage, data->refractory_time, tflite::micro::GetTensorData<float>(output));
  return kTfLiteOk;
}

}  // namespace lif_spike

TfLiteRegistration* Register_LIFSpikeLayer() {
  static TfLiteRegistration r = {lif_spike::Init, lif_spike::Free, lif_spike::Prepare,
                                 lif_spike::Invoke};
  return &r;
}

}  // namespace micro
}  // namespace ops
}  // namespace tflite
