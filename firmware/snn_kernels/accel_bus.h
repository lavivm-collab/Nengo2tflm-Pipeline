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

// Where the block design puts the core (its s_axi_control port); the BSP defines the XPAR_ name after the IP's name.
#if defined(XPAR_LIF_ACCEL_0_S_AXI_CONTROL_BASEADDR)
#define SNN_ACCEL_BASE XPAR_LIF_ACCEL_0_S_AXI_CONTROL_BASEADDR
#elif defined(XPAR_MY_NETWORK_0_S_AXI_CONTROL_BASEADDR)
#define SNN_ACCEL_BASE XPAR_MY_NETWORK_0_S_AXI_CONTROL_BASEADDR
#else
#define SNN_ACCEL_BASE 0xA0000000u
#endif

inline uint32_t SnnBusRead(uint32_t offset) { return Xil_In32(SNN_ACCEL_BASE + offset); }
inline void SnnBusWrite(uint32_t offset, uint32_t value) { Xil_Out32(SNN_ACCEL_BASE + offset, value); }
inline uint32_t SnnBusAddress(const void* p) { return (uint32_t)(uintptr_t)p; }

#endif  // SNN_ACCEL_BUS_EXTERNAL

#endif  // SNN_ACCEL_BUS_H_
