#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_context.h"

#include "snn_kernels.h"
#include "snn_math.h"

namespace tflite {
namespace ops {
namespace micro {
namespace hardware_synapse {

struct OpData {
  snn::SynapseCoeffs coeffs;
  float* state;
  int num_elements;
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  OpData* data =
      static_cast<OpData*>(context->AllocatePersistentBuffer(context, sizeof(OpData)));
  if (data == nullptr) return nullptr;
  snn::SynapseParams params;
  if (!snn::ParseSynapseOptions(reinterpret_cast<const uint8_t*>(buffer), length, &params)) {
    TF_LITE_KERNEL_LOG(context,
                       "HardwareSynapseLayer: custom_options is missing or invalid "
                       "(need tau, dt)");
    return nullptr;
  }
  data->coeffs = snn::MakeSynapseCoeffs(params);
  data->state = nullptr;
  data->num_elements = 0;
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
  // see lif_spike_layer.cc: an unranked output would be sized as one float
  TF_LITE_ENSURE_EQ(context, output->bytes, input->bytes);

  OpData* data = static_cast<OpData*>(node->user_data);
  data->num_elements = static_cast<int>(input->bytes / sizeof(float));
  data->state = static_cast<float*>(
      context->AllocatePersistentBuffer(context, data->num_elements * sizeof(float)));
  TF_LITE_ENSURE(context, data->state != nullptr);
  for (int i = 0; i < data->num_elements; ++i) {
    data->state[i] = 0.0f;
  }

  micro_context->DeallocateTempTfLiteTensor(input);
  micro_context->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus Invoke(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  OpData* data = static_cast<OpData*>(node->user_data);

  snn::SynapseStep(data->coeffs, data->num_elements, tflite::micro::GetTensorData<float>(input),
                   data->state, tflite::micro::GetTensorData<float>(output));
  return kTfLiteOk;
}

}  // namespace hardware_synapse

TfLiteRegistration* Register_HardwareSynapseLayer() {
  static TfLiteRegistration r = {hardware_synapse::Init, hardware_synapse::Free,
                                 hardware_synapse::Prepare, hardware_synapse::Invoke};
  return &r;
}

}  // namespace micro
}  // namespace ops
}  // namespace tflite
