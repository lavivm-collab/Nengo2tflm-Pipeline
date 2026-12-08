#!/bin/bash
# Builds loop_host_test on a Linux computer (the Ultra96 VM). First build the accelerator host test with the same
# environment (build_accel_host_test.sh): this script reuses its TFLM objects, kernels and model of the core.
#   TFLM=... HLS_INC=... GEN=... OUT=<the accel test's build dir>  ./build_loop_host_test.sh
#   $OUT/loop/loop_host_test <dir written by src/make_loop_reference_data.py>
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
FW=$(cd "$HERE/.." && pwd)
: "${TFLM:?set TFLM to the tensorflow_lite_v2_12 source tree}"
GEN=${GEN:-$FW/generated}
OUT=${OUT:-/tmp/accel_host_test}
[ -f "$OUT/accel_host_test.o" ] || { echo "run build_accel_host_test.sh with OUT=$OUT first"; exit 1; }
mkdir -p "$OUT/loop"

INC="-I$TFLM -I$TFLM/third_party/flatbuffers/include -I$TFLM/third_party/gemmlowp -I$TFLM/third_party/ruy \
     -I$TFLM/third_party/kissfft -I$FW/snn_kernels -I$GEN -I$HERE/stubs"
DEFS="-DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON -DTF_LITE_USE_GLOBAL_CMATH_FUNCTIONS"
CXX="g++ -std=c++17 -fno-exceptions -fno-rtti -O1 -ffunction-sections -fdata-sections -Wno-deprecated-declarations $DEFS"
K=$TFLM/tensorflow/lite/micro/kernels

# the extra TFLM kernels loops need
for src in add mul add_common mul_common call_once var_handle read_variable assign_variable; do
  [ -f "$K/$src.cc" ] && $CXX $INC -c "$K/$src.cc" -o "$OUT/loop/$src.o"
done
# accel_host_test.cc again, for its model of the core; its main() is renamed out of the way
$CXX $INC -DSNN_WITH_ACCEL_HW -DSNN_ACCEL_BUS_EXTERNAL -Dmain=accel_host_test_main -c "$HERE/accel_host_test.cc" \
     -o "$OUT/loop/fake_core.o"
$CXX $INC -DSNN_WITH_ACCEL_HW -DSNN_ACCEL_BUS_EXTERNAL -c "$HERE/loop_host_test.cc" -o "$OUT/loop/loop_host_test.o"

# everything of the accel test except its own main object
OBJS=$(ls "$OUT"/*.o | grep -v '/accel_host_test.o$')
$CXX -Wl,--gc-sections "$OUT"/loop/*.o $OBJS "$OUT"/obj/*.o -o "$OUT/loop/loop_host_test"
echo "built $OUT/loop/loop_host_test"
