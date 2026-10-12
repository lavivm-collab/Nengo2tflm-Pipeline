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

// The fused op the converter emits with fuse_ensembles=True: a whole Nengo ensemble (encode, LIF, decode, synapse) per
// call, registered under the name "LIFEnsembleAccel". Both kernels give the same output to float32 rounding:
//   Register_LIFEnsembleSoftware   plain C++, runs on any CPU
//   Register_LIFEnsembleAccel      drives the LIF accelerator core over AXI-Lite (only when SNN_WITH_ACCEL_HW is defined,
//                                  which also needs accel_bus.h and the generated lif_accel_regs.h on the include path)
TfLiteRegistration* Register_LIFEnsembleSoftware();
#ifdef SNN_WITH_ACCEL_HW
TfLiteRegistration* Register_LIFEnsembleAccel();
#endif

}  // namespace micro
}  // namespace ops
}  // namespace tflite

#endif  // SNN_KERNELS_H_
