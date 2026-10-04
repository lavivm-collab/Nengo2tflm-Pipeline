#ifndef SNN_KERNELS_H_
#define SNN_KERNELS_H_

#include "tensorflow/lite/c/common.h"

namespace tflite {
namespace ops {
namespace micro {

// Registration entry points for the converter's two custom ops, to pass to
// MicroMutableOpResolver::AddCustom() under the names "LIFSpikeLayer" / "HardwareSynapseLayer".
TfLiteRegistration* Register_LIFSpikeLayer();
TfLiteRegistration* Register_HardwareSynapseLayer();

}  // namespace micro
}  // namespace ops
}  // namespace tflite

#endif  // SNN_KERNELS_H_
