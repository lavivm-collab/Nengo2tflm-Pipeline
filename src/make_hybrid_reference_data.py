"""
Hybrid networks (ordinary TensorFlow layers in NengoDL TensorNodes + spiking ensembles) for
firmware/host_test/hybrid_host_test.cc.

Two groups: one small network per TF layer type, and larger composed networks (CNN front ends, several ensembles,
skip connections, a loop through a TF layer, a network trained in NengoDL). Every network is simulated in NengoDL,
which is the reference, and converted with the real converter. Per network this writes into firmware/generated/hybrid/:
    <name>.tflite          outputs: the network output and every ensemble's spikes
    <name>_fused.tflite    fuse_ensembles=True, network output only
    <name>.bin             int32 steps, inputs, outputs, n_ensembles, n_1..n_k; float32 input, output, spikes
and cases.txt (names), ops.txt (built-in operators used), report.txt (what failed before TFLM).

    set NENGO_DL_PATH if NengoDL is not installed in the environment
    PYTHONPATH=".;src" python src/make_hybrid_reference_data.py [name ...]
"""
import os
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")
if os.environ.get("NENGO_DL_PATH"):
    sys.path.insert(0, os.environ["NENGO_DL_PATH"])

import nengo
import numpy as np
import tensorflow as tf
import nengo_dl
from nengo.dists import Uniform
from tensorflow.lite.python import schema_py_generated as schema
from tensorflow.lite.tools import flatbuffer_utils

from layers.spike_lif import HardwareLIFEnsemble
from layers.synapse import HardwareConnection
from src.converter import convert_and_inject_complex_dag
import make_reference_data as mrd

OUT = os.path.join(mrd.OUT_DIR, "hybrid")
DT, STEPS = 0.001, 200
L = tf.keras.layers
const = tf.keras.initializers.Constant


def stimulus(size, seed, scale=1.0):
    """two random vectors, switched half way"""
    x = np.random.default_rng(seed).uniform(-scale, scale, (2, size)).astype(np.float32)
    return lambda t: x[0] if int(round(t / DT)) <= STEPS // 2 else x[1]


def ensemble(n, dims, seed, label):
    return HardwareLIFEnsemble(n, dims, neuron_type=mrd.zero_start_lif(), max_rates=Uniform(150, 350), seed=seed,
                               label=label)


def tf_layer(layer, x, shape_in=None):
    return nengo_dl.Layer(layer)(x) if shape_in is None else nengo_dl.Layer(layer)(x, shape_in=shape_in)


def spiking(x, n, dims, seed, label, synapse=0.01):
    """x (dims values) -> ensemble -> its decoded, filtered value in a pass-through node"""
    ens = ensemble(n, dims, seed, label)
    nengo.Connection(x, ens, synapse=None)
    out = nengo.Node(size_in=dims, label=label + "_out")
    HardwareConnection(ens, out, synapse=synapse, seed=seed + 1)
    return out, ens


def finish(x, size):
    out = nengo.Node(size_in=size, label="Out")
    nengo.Connection(x, out, synapse=None)
    return out


# ------------------------------------------------------------------ one network per layer type
def single(layer_factory, shape):
    """input -> [the layer under test] -> Dense(4, tanh) -> ensemble -> output"""
    def build():
        size = int(np.prod(shape))
        u = nengo.Node(stimulus(size, 11), size_out=size, label="In")
        h = tf_layer(layer_factory(), u, shape_in=shape)
        h = tf_layer(L.Dense(4, activation="tanh"), h)
        y, ens = spiking(h, 29, 4, 100, "E")
        return u, finish(y, 4), [ens]
    return build


IMG, SEQ, VEC = (6, 6, 2), (12, 6), (72,)
LAYERS = {
    "dense_relu": (lambda: L.Dense(6, activation="relu"), VEC),
    "dense_sigmoid": (lambda: L.Dense(6, activation="sigmoid"), VEC),
    "dense_softmax": (lambda: L.Dense(6, activation="softmax"), VEC),
    "dense_elu": (lambda: L.Dense(6, activation="elu"), VEC),
    "dense_swish": (lambda: L.Dense(6, activation="swish"), VEC),
    "dense_no_bias": (lambda: L.Dense(6, use_bias=False), VEC),
    "relu6": (lambda: L.ReLU(max_value=6), VEC),
    "leaky_relu": (lambda: L.LeakyReLU(0.1), VEC),
    "prelu": (lambda: L.PReLU(alpha_initializer=const(0.2)), VEC),
    "softmax_layer": (lambda: L.Softmax(), VEC),
    "dropout": (lambda: L.Dropout(0.5), VEC),
    "layer_norm": (lambda: L.LayerNormalization(), VEC),
    "batch_norm": (lambda: L.BatchNormalization(gamma_initializer=const(1.3), beta_initializer=const(0.2),
                                                moving_mean_initializer=const(0.1),
                                                moving_variance_initializer=const(0.7)), IMG),
    "conv2d_relu": (lambda: L.Conv2D(3, 3, activation="relu"), IMG),
    "conv2d_same_stride2": (lambda: L.Conv2D(3, 3, strides=2, padding="same"), IMG),
    "conv2d_dilated": (lambda: L.Conv2D(2, 3, dilation_rate=2), IMG),
    "conv2d_sigmoid": (lambda: L.Conv2D(2, 3, activation="sigmoid"), IMG),
    "conv2d_transpose": (lambda: L.Conv2DTranspose(2, 3, strides=2, padding="same"), IMG),
    "depthwise_conv2d": (lambda: L.DepthwiseConv2D(3), IMG),
    "separable_conv2d": (lambda: L.SeparableConv2D(3, 3), IMG),
    "conv1d": (lambda: L.Conv1D(3, 3, activation="relu"), SEQ),
    "max_pool_2d": (lambda: L.MaxPooling2D(2), IMG),
    "avg_pool_2d": (lambda: L.AveragePooling2D(2), IMG),
    "max_pool_1d": (lambda: L.MaxPooling1D(2), SEQ),
    "global_avg_pool": (lambda: L.GlobalAveragePooling2D(), IMG),
    "global_max_pool": (lambda: L.GlobalMaxPooling2D(), IMG),
    "zero_padding": (lambda: L.ZeroPadding2D(1), IMG),
    "cropping": (lambda: L.Cropping2D(1), IMG),
    "upsampling": (lambda: L.UpSampling2D(2), IMG),
    "reshape": (lambda: L.Reshape((12, 6)), IMG),
    "permute": (lambda: L.Permute((2, 1)), SEQ),
}


# ------------------------------------------------------------------ larger composed networks
def cnn_classifier():
    """10x10 image -> two convolutions and a pooling -> ensemble of 47 -> 10-class softmax"""
    u = nengo.Node(stimulus(100, 21), size_out=100, label="In")
    h = tf_layer(L.Conv2D(6, 3, activation="relu"), u, (10, 10, 1))
    h = tf_layer(L.MaxPooling2D(2), h, (8, 8, 6))
    h = tf_layer(L.Conv2D(8, 3, activation="relu"), h, (4, 4, 6))
    h = tf_layer(L.Dense(6, activation="tanh"), h)
    y, a = spiking(h, 47, 6, 200, "A")
    y = tf_layer(L.Dense(10, activation="softmax"), y)
    return u, finish(y, 10), [a]


def two_ensembles_with_layers():
    u = nengo.Node(stimulus(8, 22), size_out=8, label="In")
    h = tf_layer(L.Dense(4, activation="tanh"), u)
    y, a = spiking(h, 31, 4, 210, "A")
    h = tf_layer(L.Dense(3, activation="relu"), y)
    y, b = spiking(h, 23, 3, 220, "B")
    y = tf_layer(L.Dense(5, activation="softmax"), y)
    return u, finish(y, 5), [a, b]


def skip_connection():
    """a TF branch and the untouched input are summed into the next layer"""
    u = nengo.Node(stimulus(6, 23), size_out=6, label="In")
    branch = tf_layer(L.Dense(6, activation="relu"), u)
    s = nengo.Node(size_in=6, label="Sum")
    nengo.Connection(branch, s, synapse=None)
    nengo.Connection(u, s, synapse=None)
    h = tf_layer(L.Dense(4, activation="tanh"), s)
    y, a = spiking(h, 29, 4, 230, "A")
    return u, finish(y, 4), [a]


def loop_through_layer():
    """A -> TF layer -> B, and B feeds back into A (a loop that passes through an ordinary layer)"""
    u = nengo.Node(stimulus(2, 24, 0.5), size_out=2, label="In")
    a = ensemble(41, 2, 240, "A")
    nengo.Connection(u, a, synapse=None)
    mid = nengo.Node(size_in=2, label="Mid")
    HardwareConnection(a, mid, synapse=0.02, seed=241)
    h = tf_layer(L.Dense(2, activation="tanh"), mid)
    b = ensemble(35, 2, 242, "B")
    nengo.Connection(h, b, synapse=None)
    HardwareConnection(b, a, synapse=0.1, transform=0.5, seed=243)
    out = nengo.Node(size_in=2, label="Out")
    HardwareConnection(b, out, synapse=0.01, seed=244)
    return u, out, [a, b]


def image_pipeline():
    """depthwise conv, batch norm, ReLU, pooling, conv; two ensembles with a Dense layer between them"""
    u = nengo.Node(stimulus(128, 25), size_out=128, label="In")
    h = tf_layer(L.DepthwiseConv2D(3), u, (8, 8, 2))
    h = tf_layer(L.BatchNormalization(gamma_initializer=const(1.2), moving_variance_initializer=const(0.8)), h, (6, 6, 2))
    h = tf_layer(L.ReLU(), h)
    h = tf_layer(L.AveragePooling2D(2), h, (6, 6, 2))
    h = tf_layer(L.Conv2D(4, 3), h, (3, 3, 2))
    h = tf_layer(L.Dense(4, activation="tanh"), h)
    y, a = spiking(h, 33, 4, 250, "A")
    h = tf_layer(L.Dense(8, activation="relu"), y)
    y, b = spiking(h, 27, 8, 260, "B")
    y = tf_layer(L.Dense(3, activation="softmax"), y)
    return u, finish(y, 3), [a, b]


def large_ensemble():
    """200 neurons in 8 dimensions: far beyond the accelerator core, software only"""
    u = nengo.Node(stimulus(16, 26), size_out=16, label="In")
    h = tf_layer(L.Dense(8, activation="tanh"), u)
    y, a = spiking(h, 200, 8, 270, "A")
    y = tf_layer(L.Dense(5), y)
    return u, finish(y, 5), [a]


def connection(inputs, outputs, seed, into=None, out_of=None):
    """one ensemble of 29 in 2-D; `into` / `out_of` are the arguments of its input / output HardwareConnection"""
    def build():
        u = nengo.Node(stimulus(inputs, seed), size_out=inputs, label="In")
        a = ensemble(29, 2, 300, "A")
        if into is None:
            nengo.Connection(u, a, synapse=None)
        else:
            HardwareConnection(u, a, seed=301, **into)
        out = nengo.Node(size_in=outputs, label="Out")
        HardwareConnection(a, out, seed=302, **(out_of or {"synapse": 0.01}))
        return u, out, [a]
    return build


# HardwareConnection from an input node (synapse and every form of transform), and a transform on an ensemble's output
CONNECTIONS = {
    "input_synapse": connection(2, 2, 27, into={"synapse": 0.02}),
    "input_transform_scalar": connection(2, 2, 28, into={"synapse": None, "transform": 0.5}),
    "input_transform_vector": connection(2, 2, 29, into={"synapse": 0.01, "transform": [0.5, -0.8]}),
    "input_transform_matrix": connection(3, 2, 30, into={"synapse": 0.02,
                                                          "transform": [[0.8, 0.0, -0.5], [0.0, 0.6, 0.4]]}),
    "output_transform_matrix": connection(2, 3, 31, out_of={"synapse": 0.01,
                                                             "transform": [[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]]}),
}


COMPOSED = {f.__name__: f for f in (cnn_classifier, two_ensembles_with_layers, skip_connection, loop_through_layer,
                                    image_pipeline, large_ensemble)}
COMPOSED.update(CONNECTIONS)
TRAINED = "trained_cnn_classifier"
CASES = dict([(name, single(*spec)) for name, spec in LAYERS.items()] + list(COMPOSED.items()) + [(TRAINED, cnn_classifier)])


def op_names(path):
    m = flatbuffer_utils.convert_bytearray_to_object(bytearray(open(path, "rb").read()))
    names = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith("_")}
    res = []
    for sg in m.subgraphs:
        for op in sg.operators:
            oc = m.operatorCodes[op.opcodeIndex]
            code = max(oc.builtinCode, oc.deprecatedBuiltinCode)
            res.append(oc.customCode.decode() if code == schema.BuiltinOperator.CUSTOM else names[code])
    return res


def build_case(name):
    """returns the built-in operators used; raises with the stage in the message"""
    stage = "building the network"
    try:
        tf.keras.backend.clear_session()
        tf.random.set_seed(7)
        with nengo.Network(seed=31) as net:
            u, out, ensembles = CASES[name]()
            p_out = nengo.Probe(out)
            p_s = [nengo.Probe(e.neurons) for e in ensembles]
        stage = "simulating in NengoDL"
        with nengo_dl.Simulator(net, dt=DT, progress_bar=False, device="/cpu:0") as sim:
            if name == TRAINED:
                x = np.asarray(u.output(DT), np.float32)
                target = np.eye(out.size_in, dtype=np.float32)[3]
                sim.compile(optimizer=tf.optimizers.SGD(0.3), loss={p_out: tf.losses.mse})
                hist = sim.fit({u: np.tile(x, (1, 40, 1))}, {p_out: np.tile(target, (1, 40, 1))}, epochs=60, verbose=0)
                print("  trained: loss %.4f -> %.4f" % (hist.history["loss"][0], hist.history["loss"][-1]))
                sim.reset()
            sim.run_steps(STEPS)
            y = np.asarray(sim.data[p_out], np.float32).reshape(STEPS, -1)
            spikes = [np.asarray(sim.data[p], np.float32).reshape(STEPS, -1) for p in p_s]
            x = np.array([u.output((k + 1) * DT) for k in range(STEPS)], np.float32)
            sizes = [y.shape[1]] + [e.n_neurons for e in ensembles]
            assert len(set(sizes)) == len(sizes), "outputs are told apart by size: %s" % sizes
            stage = "converting"
            path = os.path.join(OUT, name + ".tflite")
            convert_and_inject_complex_dag(sim, net, u, [out] + ensembles, path)
            stage = "converting with fusion"
            fused = os.path.join(OUT, name + "_fused.tflite")
            convert_and_inject_complex_dag(sim, net, u, out, fused, fuse_ensembles=True)
    except Exception as ex:
        lines = [l for l in str(ex).strip().splitlines() if l.strip()]
        raise RuntimeError("%s: %s: %s" % (stage, type(ex).__name__, " | ".join(lines[:3])[:300]))
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        np.array([STEPS, x.shape[1], y.shape[1], len(ensembles)] + [e.n_neurons for e in ensembles], np.int32).tofile(f)
        for arr in [x, y] + spikes:
            np.asarray(arr, np.float32).tofile(f)
    ops = op_names(path)
    print("  %-26s spikes=%-6d ops: %s" % (name, sum(int((s > 0).sum()) for s in spikes), " ".join(
        o for o in ops if o not in ("LIFSpikeLayer", "HardwareSynapseLayer"))[:120]))
    return set(ops + op_names(fused))


# resolver method for every built-in operator the board cases may use
BOARD_METHODS = {"ADD": "AddAdd", "CALL_ONCE": "AddCallOnce", "CONV_2D": "AddConv2D", "FULLY_CONNECTED": "AddFullyConnected",
                 "MAX_POOL_2D": "AddMaxPool2D", "MUL": "AddMul", "READ_VARIABLE": "AddReadVariable",
                 "ASSIGN_VARIABLE": "AddAssignVariable", "RESHAPE": "AddReshape", "SOFTMAX": "AddSoftmax",
                 "TANH": "AddTanh", "VAR_HANDLE": "AddVarHandle"}


def write_board_header(names, steps):
    """hybrid_cases.h for firmware/hybrid_verify_app, from the files of an earlier run of this script."""
    ops, rows = set(), []
    path = os.path.join(mrd.OUT_DIR, "hybrid_cases.h")
    with open(path, "w") as f:
        f.write("// AUTO-GENERATED by src/make_hybrid_reference_data.py --board - do not edit.\n#pragma once\n\n"
                "struct HybridCase {\n  const char* name;\n  int steps, inputs, outputs, n_ens, n[2];\n"
                "  int n_fused, core_n;   // fused ensembles, and the neurons of the fused one when there is exactly one\n"
                "  const unsigned char* model;   // outputs: network output + every ensemble's spikes\n"
                "  const unsigned char* fused;   // fuse_ensembles=True; network output only\n"
                "  const float* in;\n  const float* out;\n  const float* spikes;   // steps x (n[0] + n[1])\n};\n\n")
        for name in names:
            with open(os.path.join(OUT, name + ".bin"), "rb") as b:
                total, inputs, outputs, n_ens = np.fromfile(b, np.int32, 4)
                n = [int(v) for v in np.fromfile(b, np.int32, n_ens)]
                x = np.fromfile(b, np.float32, total * inputs).reshape(total, inputs)[:steps]
                y = np.fromfile(b, np.float32, total * outputs).reshape(total, outputs)[:steps]
                s = np.concatenate([np.fromfile(b, np.float32, total * k).reshape(total, k) for k in n], axis=1)[:steps]
            for suffix, tag in (("", "model"), ("_fused", "fused")):
                p = os.path.join(OUT, name + suffix + ".tflite")
                ops |= set(op_names(p))
                f.write("alignas(16) static const unsigned char %s_%s[] = {\n%s\n};\n"
                        % (name, tag, mrd.c_bytes(open(p, "rb").read())))
            for tag, arr in (("in", x), ("out", y), ("spikes", s)):
                f.write("static const float %s_%s[] = {\n%s\n};\n" % (name, tag, mrd.c_floats(arr)))
            n_fused = op_names(os.path.join(OUT, name + "_fused.tflite")).count("LIFEnsembleAccel")
            rows.append('  {"%s", %d, %d, %d, %d, {%d, %d}, %d, %d, %s_model, %s_fused, %s_in, %s_out, %s_spikes},' % (
                (name, len(x), inputs, outputs, n_ens, n[0], n[1] if len(n) > 1 else 0, n_fused,
                 n[0] if n_fused == 1 else 0) + (name,) * 5))
        f.write("static const HybridCase kHybridCases[] = {\n%s\n};\nstatic const int kNumHybridCases = %d;\n"
                % ("\n".join(rows), len(rows)))
        builtins = sorted(ops - {"LIFSpikeLayer", "HardwareSynapseLayer", "LIFEnsembleAccel"})
        f.write("\ntemplate <class Resolver>\nstatic void AddBuiltins(Resolver& r) {\n%s}\n"
                % "".join("  r.%s();\n" % BOARD_METHODS[op] for op in builtins))
    return path


BOARD_CASES = ["dense_relu", "input_transform_matrix", "conv2d_relu", "skip_connection", "loop_through_layer",
               "two_ensembles_with_layers", "cnn_classifier"]


def main():
    if sys.argv[1:2] == ["--board"]:
        print("wrote", write_board_header(sys.argv[2:] or BOARD_CASES, steps=120))
        return
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or list(CASES)
    done, ops, report = [], set(), []
    for name in names:
        try:
            ops |= build_case(name)
            done.append(name)
        except RuntimeError as ex:
            report.append("%s\t%s" % (name, ex))
            print("  %-26s FAILED %s" % (name, ex))
    custom = {"LIFSpikeLayer", "HardwareSynapseLayer", "LIFEnsembleAccel"}
    for fname, lines in (("cases.txt", done), ("ops.txt", sorted(ops - custom)), ("report.txt", report)):
        with open(os.path.join(OUT, fname), "w", newline="\n") as f:
            f.write("".join(line + "\n" for line in lines))
    print("\n%d of %d networks simulated and converted; %d failed before TFLM" % (len(done), len(names), len(report)))


if __name__ == "__main__":
    main()
