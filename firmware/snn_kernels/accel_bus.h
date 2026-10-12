// How the LIFEnsembleAccel kernel reaches the LIF accelerator core: three functions, so the same driver code runs on the
// board (real AXI-Lite accesses) and in the host test (a software model of the core behind the same register interface).
//
//   SnnBusRead/Write(offset)  one 32-bit access at <core base address> + offset
//   SnnBusAddress(p)          what to write into one of the core's pointer registers so that the core's AXI master
//                             reads the data at p. On the 32-bit MicroBlaze this is the pointer itself (the core reaches
//                             DDR at the same addresses); the host test hands out small handles instead.
//
// Define SNN_ACCEL_BUS_EXTERNAL to supply the three functions yourself (host test).
#ifndef SNN_ACCEL_BUS_H_
#define SNN_ACCEL_BUS_H_

#include <stdint.h>

#ifdef SNN_ACCEL_BUS_EXTERNAL

uint32_t SnnBusRead(uint32_t offset);
void SnnBusWrite(uint32_t offset, uint32_t value);
uint32_t SnnBusAddress(const void* p);

#else

#include "xil_io.h"
#include "xparameters.h"

// The base address is NOT taken from the BSP: xparameters.h lists the core at the address the CORE'S OWN master port
// sees it at (0x80020000, because the core's master segments still include its own control port), while the
// MicroBlaze reaches it at 0xA0000000 (Address Editor: microblaze_0 > lif_accel_0). Using XPAR_..._BASEADDR would
// make every access miss the core. Override with -DSNN_ACCEL_BASE=0x... if the block design changes.
#ifndef SNN_ACCEL_BASE
#define SNN_ACCEL_BASE 0xA0000000u
#endif

inline uint32_t SnnBusRead(uint32_t offset) { return Xil_In32(SNN_ACCEL_BASE + offset); }
inline void SnnBusWrite(uint32_t offset, uint32_t value) { Xil_Out32(SNN_ACCEL_BASE + offset, value); }
inline uint32_t SnnBusAddress(const void* p) { return (uint32_t)(uintptr_t)p; }

#endif  // SNN_ACCEL_BUS_EXTERNAL

#endif  // SNN_ACCEL_BUS_H_
