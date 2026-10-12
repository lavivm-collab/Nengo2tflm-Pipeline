"""
Checks the LIF-ensemble fusion pass of the converter (converter.fuse_lif_ensembles) against real Nengo networks.

For each network the same Nengo model is converted twice: the usual four ops (FC, LIFSpikeLayer, FC, HardwareSynapseLayer)
and with fuse_ensembles=True. The fused model must

  * contain exactly one op, LIFEnsembleAccel, with inputs [x, encoders, bias, decoders] whose values ARE what Nengo solved
    (scaled encoders = encoders * gain, bias, decoder weights) and the right shapes,
  * carry the LIF and synapse constants in its custom_options,
  * have lost the intermediate tensors (neuron current, spikes, decoded value, decoder bias) and keep consistent graph
    inputs/outputs/signature indices;
and chains the core cannot run (no synapse, i.e. no HardwareSynapseLayer) must be left untouched.

Run from the repo root:  PYTHONPATH=.;src python src/check_fusion.py
"""
import os
import sys
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import nengo
from nengo.dists import Uniform
from tensorflow.lite.tools import flatbuffer_utils

import make_reference_data as mrd
from layers.spike_lif import HardwareLIFEnsemble
from layers.synapse import HardwareConnection
from src.converter import convert_and_inject_complex_dag, FUSED_OP_NAME

fails = 0


def check(cond, msg):
    global fails
    if not cond:
        fails += 1
        print("  FAIL:", msg)
    return cond


def build(n, dims, syn_tau, seed):
    model = nengo.Network(label="fusion check", seed=seed)
    with model:
        neurons = HardwareLIFEnsemble(n, dimensions=dims, max_rates=Uniform(100, 300), label="Ens",
                                      neuron_type=mrd.zero_start_lif(0.02, 0.002))
        src = nengo.Node(lambda t: [np.sin((k + 1) * t) for k in range(dims)], size_out=dims, label="In")
        nengo.Connection(src, neurons, synapse=None)
        out = nengo.Node(size_in=dims, label="Out")
        conn = HardwareConnection(neurons, out, synapse=syn_tau)
    with nengo.Simulator(model, dt=0.001, progress_bar=False) as sim:
        sim.run_steps(5)
    return model, sim, src, out, neurons, conn


def convert(model, sim, src, out, fuse):
    path = os.path.join(tempfile.mkdtemp(), "m.tflite")
    convert_and_inject_complex_dag(sim=sim, network=model, start_nodes=src, output_nodes=out, tflite_path=path,
                                   fuse_ensembles=fuse)
    return open(path, "rb").read()


def run_case(name, n, dims, syn_tau, seed, expect_fused):
    print("%s: %d neurons, %d-D, synapse %s" % (name, n, dims, syn_tau))
    model, sim, src, out, neurons, conn = build(n, dims, syn_tau, seed)
    plain = convert(model, sim, src, out, fuse=False)
    fused = convert(model, sim, src, out, fuse=True)
    p_ops, p_t = mrd.tflite_summary(plain)
    f_ops, f_t = mrd.tflite_summary(fused)
    kinds = [o[0] for o in f_ops]
    print("   plain ops %s   fused ops %s   tensors %d -> %d" % ([o[0] for o in p_ops], kinds, len(p_t), len(f_t)))
    if not expect_fused:
        check(kinds == [o[0] for o in p_ops], "a chain the core cannot run must stay as it was")
        check(len(f_t) == len(p_t), "tensors of an untouched model must not change")
        return
    if not check(kinds == [FUSED_OP_NAME], "expected one %s op, got %s" % (FUSED_OP_NAME, kinds)):
        return
    _, ins, outs, opts = f_ops[0]
    shapes = [f_t[i]["shape"] for i in ins]
    check(shapes == [[1, dims], [n, dims], [n], [dims, n]], "input shapes %s" % shapes)
    check(f_t[outs[0]]["shape"] == [1, dims] and f_t[outs[0]]["has_rank"], "output must be ranked [1, dims]")
    gain, enc, bias = sim.data[neurons].gain, sim.data[neurons].encoders, sim.data[neurons].bias
    check(np.allclose(f_t[ins[1]]["value"], (enc * gain[:, None]).ravel(), rtol=1e-6), "encoder weights differ from Nengo's")
    check(np.allclose(f_t[ins[2]]["value"], bias, rtol=1e-6), "bias differs from Nengo's")
    check(np.allclose(f_t[ins[3]]["value"], sim.data[conn].weights.ravel(), rtol=1e-6), "decoders differ from Nengo's")
    want = dict(tau_rc=0.02, tau_ref=0.002, v_threshold=1.0, dt=0.001, tau=syn_tau)
    for k, v in want.items():
        check(k in opts and np.isclose(opts[k], v, rtol=1e-6), "option %s: %s (want %s)" % (k, opts.get(k), v))
    check(len(f_t) == 5, "fused model should have exactly 5 tensors (x, 3 weights, y), has %d" % len(f_t))
    m = flatbuffer_utils.convert_bytearray_to_object(fused)
    sg = m.subgraphs[0]
    check(list(sg.inputs) == [ins[0]] and list(sg.outputs) == [outs[0]], "graph inputs/outputs must point at x and y")
    for sd in m.signatureDefs or []:
        for tm in list(sd.inputs) + list(sd.outputs):
            check(0 <= tm.tensorIndex < len(sg.tensors), "signature tensor index %d out of range" % tm.tensorIndex)
    print("   weights, biases, constants, shapes and indices all match Nengo")


run_case("two neurons", 2, 1, 0.01, 7, expect_fused=True)
run_case("32 neurons 2-D", 32, 2, 0.005, 11, expect_fused=True)
run_case("30 neurons 5-D", 30, 5, 0.01, 13, expect_fused=True)
# no synapse on the output connection: there is no HardwareSynapseLayer, the pattern does not match, nothing changes
run_case("no synapse", 16, 1, None, 3, expect_fused=False)
print("\nFUSION CHECK: %s (%d failed checks)" % ("PASS" if fails == 0 else "FAIL", fails))
sys.exit(1 if fails else 0)
