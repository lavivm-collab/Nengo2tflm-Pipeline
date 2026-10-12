#!/bin/bash
# Builds and runs accel_host_test on a Linux computer (the Ultra96 VM).
#   TFLM=<tensorflow_lite_v2_12 source tree>  HLS_INC=<Vitis HLS include dir>  GEN=<dir with the generated headers,
#   including lif_accel_regs.h>  OUT=<build dir>   ./build_accel_host_test.sh
# The TFLM sources are compiled once into $OUT/obj and reused; only our files are rebuilt on later runs.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
FW=$(cd "$HERE/.." && pwd)
: "${TFLM:?set TFLM to the tensorflow_lite_v2_12 source tree}"
: "${HLS_INC:?set HLS_INC to the Vitis HLS include directory}"
GEN=${GEN:-$FW/generated}
OUT=${OUT:-/tmp/accel_host_test}
mkdir -p "$OUT/obj"

INC="-I$TFLM -I$TFLM/third_party/flatbuffers/include -I$TFLM/third_party/gemmlowp -I$TFLM/third_party/ruy \
     -I$TFLM/third_party/kissfft -I$FW/snn_kernels -I$GEN -I$HERE/stubs"
DEFS="-DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON -DTF_LITE_USE_GLOBAL_CMATH_FUNCTIONS"
CXX="g++ -std=c++17 -fno-exceptions -fno-rtti -O1 -g -ffunction-sections -fdata-sections -Wno-deprecated-declarations $DEFS"

L=$TFLM/tensorflow/lite
SRCS="$L/micro/*.cc $L/micro/arena_allocator/single_arena_buffer_allocator.cc \
      $L/micro/arena_allocator/non_persistent_arena_buffer_allocator.cc \
      $L/micro/arena_allocator/persistent_arena_buffer_allocator.cc \
      $L/micro/memory_planner/greedy_memory_planner.cc $L/micro/memory_planner/linear_memory_planner.cc \
      $L/micro/kernels/fully_connected.cc $L/micro/kernels/fully_connected_common.cc $L/micro/kernels/kernel_util.cc \
      $L/core/api/*.cc $L/c/common.cc $L/kernels/kernel_util.cc $L/kernels/internal/quantization_util.cc \
      $L/kernels/internal/portable_tensor_utils.cc $L/schema/schema_utils.cc"
# the TFLM files that are only for tests, other chips or other build setups
SKIP="test_helper_custom_ops mock_micro_graph recording_micro_allocator recording_single_arena fake_micro_context \
      system_setup micro_time"

compile() {  # compile <src> -> $OUT/obj/<flattened>.o if newer
  local src=$1 obj="$OUT/obj/$(echo "$1" | tr '/' '_').o"
  if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then $CXX $INC -c "$src" -o "$obj" || return 1; fi
}
export -f compile; export CXX INC OUT

LIST=""
for f in $SRCS; do
  skip=0; for s in $SKIP; do case "$f" in *"$s"*) skip=1;; esac; done
  [ $skip = 0 ] && LIST="$LIST $f"
done
echo "$LIST" | tr ' ' '\n' | grep . | xargs -P 8 -I{} bash -c 'compile {}'

# ours: always rebuilt (small)
HLS="-I$HERE/hls_shim -I$HLS_INC"          # hls_shim first: it replaces <hls_math.h>
$CXX $INC -DSNN_WITH_ACCEL_HW -DSNN_ACCEL_BUS_EXTERNAL -c "$FW/snn_kernels/lif_ensemble_accel.cc" -o "$OUT/lif_ensemble_accel.o"
for k in lif_spike_layer hardware_synapse_layer; do
  $CXX $INC -c "$FW/snn_kernels/$k.cc" -o "$OUT/$k.o"
done
$CXX $INC -DSNN_WITH_ACCEL_HW -DSNN_ACCEL_BUS_EXTERNAL -c "$HERE/accel_host_test.cc" -o "$OUT/accel_host_test.o"
g++ -std=c++17 -O1 -g $HLS -DENABLE_PES=0 -c "$FW/accel/lif_accel.cpp" -o "$OUT/lif_accel.o"
# the clock the TFLM profiler asks for (there is no timer on the host: a constant is enough)
cat > "$OUT/host_support.cc" << 'EOS'
#include <cstdint>
#include <cstdio>
namespace tflite { uint32_t ticks_per_second() { return 1000000; } uint32_t GetCurrentTimeTicks() { return 0; } }
EOS
$CXX $INC -c "$OUT/host_support.cc" -o "$OUT/host_support.o"
$CXX -Wl,--gc-sections "$OUT"/*.o "$OUT"/obj/*.o -o "$OUT/accel_host_test"
echo "built $OUT/accel_host_test"
"$OUT/accel_host_test"
