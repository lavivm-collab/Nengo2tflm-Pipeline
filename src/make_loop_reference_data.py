"""
Converted models and Nengo ground truth for networks WITH LOOPS, for firmware/host_test/loop_host_test.cc.

Every network goes through the real converter. Per network this writes, into firmware/generated/loops/:
    <name>.tflite         the converted model; its outputs are the network output and every ensemble's spikes
    <name>_open.tflite    the same network with the loop connections' weights set to zero (negative control)
    <name>_fused.tflite   converted with fuse_ensembles=True, output only (ensembles that qualify are fused)
    <name>.bin            Nengo's data: int32 steps, dims, n_ensembles, n_1..n_k, variables; then float32 arrays
                          input[steps*dims], output[steps*dims], spikes_1[steps*n_1], ...

Run from the repo root:  PYTHONPATH=".;src" python src/make_loop_reference_data.py [--steps N]
"""
import argparse
import os

import nengo
import numpy as np
from nengo.dists import Uniform
from tensorflow.lite.tools import flatbuffer_utils

from layers.spike_lif import HardwareLIFEnsemble
from layers.synapse import HardwareConnection
from src.converter import convert_and_inject_complex_dag, find_loop_connections, FUSED_OP_NAME
import make_reference_data as mrd

OUT = os.path.join(mrd.OUT_DIR, "loops")
DT = 0.001


def ensemble(n, dims, label, max_rates=Uniform(200, 400)):
    return HardwareLIFEnsemble(n, dims, neuron_type=mrd.zero_start_lif(), max_rates=max_rates, label=label)


def pulse(values, until):
    values = np.asarray(values, float)
    return lambda t: values if t < until else np.zeros_like(values)


# Each builder takes `gain` (1 = as designed, 0 = loop connections carry nothing) and returns
# (network, input node, output node, ensembles in the order their spikes are reported).
def self_integrator(gain):
    with nengo.Network(label="self_integrator", seed=21) as net:
        u = nengo.Node(lambda t: 1.0 if t < 0.5 else (0.0 if t < 1.0 else -1.0), size_out=1, label="In")
        a = ensemble(24, 1, "A")
        out = nengo.Node(size_in=1, label="Out")
        nengo.Connection(u, a, synapse=None)
        HardwareConnection(a, a, synapse=0.1, transform=gain * 1.0)
        HardwareConnection(a, out, synapse=0.01)
    return net, u, out, [a]


def self_oscillator(gain):
    w, tau = 2 * np.pi, 0.1
    with nengo.Network(label="self_oscillator", seed=25) as net:
        u = nengo.Node(pulse([1.0, 0.0], 0.1), size_out=2, label="In")
        a = ensemble(32, 2, "A")
        out = nengo.Node(size_in=2, label="Out")
        nengo.Connection(u, a, synapse=None)
        HardwareConnection(a, a, synapse=tau, transform=gain * np.array([[1.0, -w * tau], [w * tau, 1.0]]))
        HardwareConnection(a, out, synapse=0.01)
    return net, u, out, [a]


def two_ensembles(gain):
    """input -> A -> B -> out, and B -> A closes the loop"""
    with nengo.Network(label="two_ensembles", seed=5) as net:
        u = nengo.Node(pulse([0.5], 0.5), size_out=1, label="In")
        a = ensemble(30, 1, "A", Uniform(200, 400))
        b = ensemble(25, 1, "B", Uniform(200, 400))
        out = nengo.Node(size_in=1, label="Out")
        nengo.Connection(u, a, synapse=None)
        HardwareConnection(a, b, synapse=0.02)
        HardwareConnection(b, a, synapse=0.1, transform=gain * 0.9)
        HardwareConnection(b, out, synapse=0.01)
    return net, u, out, [a, b]


def ring_of_three(gain):
    """A -> B -> C -> A in two dimensions; only C -> A needs a variable"""
    with nengo.Network(label="ring_of_three", seed=9) as net:
        u = nengo.Node(pulse([0.6, -0.4], 0.2), size_out=2, label="In")
        a, b, c = ensemble(28, 2, "A"), ensemble(26, 2, "B"), ensemble(22, 2, "C")
        out = nengo.Node(size_in=2, label="Out")
        nengo.Connection(u, a, synapse=None)
        HardwareConnection(a, b, synapse=0.01)
        HardwareConnection(b, c, synapse=0.01)
        HardwareConnection(c, a, synapse=0.05, transform=gain * 0.8 * np.array([[0.0, 1.0], [1.0, 0.0]]))
        HardwareConnection(c, out, synapse=0.01)
    return net, u, out, [a, b, c]


def two_loops(gain):
    """A feeds itself AND takes feedback from B: two variables"""
    with nengo.Network(label="two_loops", seed=13) as net:
        u = nengo.Node(pulse([0.7], 0.3), size_out=1, label="In")
        a, b = ensemble(24, 1, "A"), ensemble(20, 1, "B")
        out = nengo.Node(size_in=1, label="Out")
        nengo.Connection(u, a, synapse=None)
        HardwareConnection(a, a, synapse=0.05, transform=gain * 0.5)
        HardwareConnection(a, b, synapse=0.02)
        HardwareConnection(b, a, synapse=0.1, transform=gain * 0.4)
        HardwareConnection(b, out, synapse=0.01)
    return net, u, out, [a, b]


CASES = [(self_integrator, 1, 1500), (self_oscillator, 1, 1500), (two_ensembles, 1, 1500), (ring_of_three, 1, 1000),
         (two_loops, 2, 1500)]          # builder, expected number of variables, timesteps


def op_names(path):
    m = flatbuffer_utils.convert_bytearray_to_object(bytearray(open(path, "rb").read()))
    from tensorflow.lite.python import schema_py_generated as schema
    names = {v: k for k, v in schema.BuiltinOperator.__dict__.items() if not k.startswith("_")}
    res = []
    for op in m.subgraphs[0].operators:
        oc = m.operatorCodes[op.opcodeIndex]
        code = max(oc.builtinCode, oc.deprecatedBuiltinCode)
        res.append(oc.customCode.decode() if code == schema.BuiltinOperator.CUSTOM else names[code])
    return res


def build(builder, n_vars, steps):
    net, u, out, ensembles = builder(1.0)
    name = net.label
    with net:
        pu, po = nengo.Probe(u), nengo.Probe(out)
        ps = [nengo.Probe(e.neurons) for e in ensembles]
    cut = find_loop_connections(net)
    assert len(cut) == n_vars, "%s: expected %d cut connections, got %s" % (name, n_vars, cut)
    with nengo.Simulator(net, dt=DT, progress_bar=False) as sim:
        sim.run_steps(steps)
        path = os.path.join(OUT, name + ".tflite")
        convert_and_inject_complex_dag(sim, net, u, [out] + ensembles, path)
        fused = os.path.join(OUT, name + "_fused.tflite")
        convert_and_inject_complex_dag(sim, net, u, out, fused, fuse_ensembles=True)

    net0, u0, out0, ens0 = builder(0.0)
    with nengo.Simulator(net0, dt=DT, progress_bar=False) as sim0:
        convert_and_inject_complex_dag(sim0, net0, u0, [out0] + ens0, os.path.join(OUT, name + "_open.tflite"))

    dims = u.size_out
    sizes = [dims] + [e.n_neurons for e in ensembles]
    assert len(set(sizes)) == len(sizes), "outputs are told apart by size: %s" % sizes
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        np.array([steps, dims, len(ensembles)] + [e.n_neurons for e in ensembles] + [n_vars], np.int32).tofile(f)
        for arr in [sim.data[pu], sim.data[po]] + [sim.data[p] for p in ps]:
            np.asarray(arr, np.float32).tofile(f)
    kinds = op_names(fused)
    print("%-16s variables=%d steps=%d spikes=%-6d fused ensembles=%d  ops: %s"
          % (name, n_vars, steps, sum(int((sim.data[p] > 0).sum()) for p in ps), kinds.count(FUSED_OP_NAME),
             " ".join(op_names(path))))


def write_board_header(out_dir, steps):
    """loop_cases.h for firmware/loop_verify_app: each network's models and its first `steps` timesteps of Nengo data."""
    def data(name):
        with open(os.path.join(out_dir, name + ".bin"), "rb") as f:
            total, dims, n_ens = np.fromfile(f, np.int32, 3)
            n = np.fromfile(f, np.int32, n_ens)
            np.fromfile(f, np.int32, 1)
            u = np.fromfile(f, np.float32, total * dims).reshape(total, dims)
            y = np.fromfile(f, np.float32, total * dims).reshape(total, dims)
            s = [np.fromfile(f, np.float32, total * k).reshape(total, k) for k in n]
        return dims, n, u[:steps], y[:steps], np.concatenate(s, axis=1)[:steps]

    path = os.path.join(mrd.OUT_DIR, "loop_cases.h")
    names, rows = [b(1.0)[0].label for b, _, _ in CASES], []
    with open(path, "w") as f:
        f.write("// AUTO-GENERATED by src/make_loop_reference_data.py - do not edit.\n#pragma once\n\n"
                "struct LoopCase {\n  const char* name;\n  int steps, dims, n_ens, n[3];\n"
                "  int n_fused;                  // ensembles fused in the fused model (the core takes exactly one)\n"
                "  const unsigned char* model;   // unfused; outputs: network output + every ensemble's spikes\n"
                "  const unsigned char* fused;   // fuse_ensembles=True; output only\n"
                "  const float* in;              // steps x dims\n  const float* out;             // steps x dims\n"
                "  const float* spikes;          // steps x (n[0] + n[1] + ...)\n};\n\n")
        for name in names:
            dims, n, u, y, s = data(name)
            for suffix, tag in (("", "model"), ("_fused", "fused")):
                blob = open(os.path.join(out_dir, name + suffix + ".tflite"), "rb").read()
                f.write("alignas(16) static const unsigned char %s_%s[] = {\n%s\n};\n" % (name, tag, mrd.c_bytes(blob)))
            for tag, arr in (("in", u), ("out", y), ("spikes", s)):
                f.write("static const float %s_%s[] = {\n%s\n};\n" % (name, tag, mrd.c_floats(arr)))
            ns = list(map(int, n)) + [0] * (3 - len(n))
            n_fused = op_names(os.path.join(out_dir, name + "_fused.tflite")).count(FUSED_OP_NAME)
            rows.append('  {"%s", %d, %d, %d, {%d, %d, %d}, %d, %s_model, %s_fused, %s_in, %s_out, %s_spikes},'
                        % ((name, len(u), dims, len(n)) + tuple(ns) + (n_fused,) + (name,) * 5))
        f.write("static const LoopCase kLoopCases[] = {\n%s\n};\nstatic const int kNumLoopCases = %d;\n"
                % ("\n".join(rows), len(rows)))
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board-steps", type=int, default=0, help="also write loop_cases.h with this many steps")
    parser.add_argument("--steps", type=int, default=0, help="run every network this long (default: per case)")
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    globals()["OUT"] = args.out
    os.makedirs(args.out, exist_ok=True)
    for builder, n_vars, steps in CASES:
        build(builder, n_vars, args.steps or steps)
    if args.board_steps:
        print("wrote", write_board_header(args.out, args.board_steps))


if __name__ == "__main__":
    main()
