#!/bin/bash
# Builds and runs hybrid_host_test on a Linux computer (the Ultra96 VM).
#   TFLM=<tensorflow_lite_v2_12 source tree>  DATA=<dir written by src/make_hybrid_reference_data.py>  OUT=<build dir>
#   ./build_hybrid_host_test.sh
# Every TFLM reference kernel is compiled; the resolver registers the built-in operators listed in $DATA/ops.txt. The
# platform's modified kernels can send int8 work to its accelerator: here that path is switched off (stand-in header).
HERE=$(cd "$(dirname "$0")" && pwd)
FW=$(cd "$HERE/.." && pwd)
: "${TFLM:?set TFLM to the tensorflow_lite_v2_12 source tree}"
DATA=${DATA:-$FW/generated/hybrid}
OUT=${OUT:-/tmp/hybrid_host_test}
mkdir -p "$OUT/obj" "$OUT/inc"
L=$TFLM/tensorflow/lite
K=$L/micro/kernels

cat > "$OUT/inc/tfliteaccel.h" << 'EOS'
#pragma once
#include <cstdint>
typedef signed char int8;
#define HWFlag_conv2d 0
#define HWFlag_depthwiseConv2d 0
#define HWFlag_fullconn 0
#define HWFlag_softmax 0
#define HWFlag_maxpool 0
template <class... A>
inline void tfliteAccelHW(A...) {}
EOS

INC="-I$OUT/inc -I$TFLM -I$TFLM/third_party/flatbuffers/include -I$TFLM/third_party/gemmlowp -I$TFLM/third_party/ruy \
     -I$TFLM/third_party/kissfft -I$FW/snn_kernels -I$HERE/stubs"
DEFS="-DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON -DTF_LITE_USE_GLOBAL_CMATH_FUNCTIONS"
CXX="g++ -std=c++17 -fno-exceptions -fno-rtti -O1 -ffunction-sections -fdata-sections -w $DEFS"

# the resolver: one Add... line per operator the models use, taken from the resolver header's own method names
RES=$L/micro/micro_mutable_op_resolver.h
{
  echo "static void AddBuiltins(Resolver& r) {"
  while read -r op; do
    op=${op%$'\r'}; [ -z "$op" ] && continue
    want=$(echo "$op" | tr -d '_' | tr 'A-Z' 'a-z')
    method=$(grep -oE "TfLiteStatus Add[A-Za-z0-9]+\(" "$RES" | awk '{print $2}' | tr -d '(' | awk -v w="add$want" 'tolower($0)==w' | head -1)
    if [ -n "$method" ]; then echo "  r.$method();"; else echo "NO TFLM OPERATOR FOR $op" >&2; fi
  done < "$DATA/ops.txt"
  echo "}"
} > "$OUT/inc/hybrid_resolver.inc"
echo "resolver: $(grep -c 'r\.Add' "$OUT/inc/hybrid_resolver.inc") built-in operators"

SRCS="$L/micro/*.cc $L/micro/arena_allocator/*.cc $L/micro/memory_planner/greedy_memory_planner.cc \
      $L/micro/memory_planner/linear_memory_planner.cc $L/core/api/*.cc $L/c/common.cc $L/kernels/kernel_util.cc \
      $L/kernels/internal/*.cc $L/schema/schema_utils.cc $K/*.cc"
SKIP="test_helper mock_micro_graph recording_micro_allocator recording_single_arena fake_micro_context system_setup micro_time _test"
for f in $SRCS; do
  skip=0; for s in $SKIP; do case "$(basename $f)" in *"$s"*) skip=1;; esac; done
  [ $skip = 0 ] && echo $f
done > "$OUT/list.txt"
compile() {
  local obj="$OUT/obj/$(echo "$1" | tr '/' '_').o"
  [ -f "$obj" ] || $CXX $INC -c "$1" -o "$obj" 2> "$obj.err" || echo "DID NOT COMPILE: $(basename $1)"
}
export -f compile; export CXX INC OUT
xargs -P 8 -I{} bash -c 'compile {}' < "$OUT/list.txt"

set -e
for k in lif_spike_layer hardware_synapse_layer lif_ensemble_accel; do
  $CXX $INC -c "$FW/snn_kernels/$k.cc" -o "$OUT/$k.o"
done
$CXX $INC -I"$OUT/inc" -c "$HERE/hybrid_host_test.cc" -o "$OUT/hybrid_host_test.o"
cat > "$OUT/host_support.cc" << 'EOS'
#include <cstdint>
namespace tflite { uint32_t ticks_per_second() { return 1000000; } uint32_t GetCurrentTimeTicks() { return 0; } }
EOS
$CXX $INC -c "$OUT/host_support.cc" -o "$OUT/host_support.o"
$CXX -Wl,--gc-sections "$OUT"/*.o "$OUT"/obj/*.o -o "$OUT/hybrid_host_test"
echo "built $OUT/hybrid_host_test"
"$OUT/hybrid_host_test" "$DATA"
