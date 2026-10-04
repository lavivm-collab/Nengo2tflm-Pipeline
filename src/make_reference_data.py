"""
Generate the data that proves the TFLM kernels reproduce Nengo.

Everything comes from real Nengo simulations (the ground truth), so the model, the input the
device replays and the output it must produce can never drift apart:

  firmware/generated/two_neurons_ref_data.h  the converter's real .tflite as a byte array, the
                                             input sequence, and Nengo's output for it (for the
                                             on-device check, firmware/verify_app)
  firmware/generated/kernel_cases.h          Nengo's per-step neuron input, spikes and filtered
                                             output for several configurations, including
                                             non-default dt/tau and a larger 2-D ensemble (for
                                             the kernel-level host test, firmware/host_test)

Semantics this pins down (each verified against Nengo, see the asserts below):
  * neurons start at zero voltage - Nengo's default draws Uniform(0, 1) initial voltages, which a
    device cannot reproduce, so every reference network pins the initial state to 0
  * a spike outputs amplitude/dt (not 1.0), because the decoders were solved against rates in Hz
  * Nengo's synapse emits its state BEFORE absorbing the current input: a one-timestep delay

Run from the repo root:  PYTHONPATH=.;src python src/make_reference_data.py
"""
import os
import sys
import tempfile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import nengo
from nengo.dists import Choice, Uniform
from flatbuffers import flexbuffers
from tensorflow.lite.python import schema_py_generated as fb

from layers.spike_lif import HardwareLIFEnsemble
from layers.synapse import HardwareConnection
from src.converter import convert_and_inject_complex_dag

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "firmware", "generated")


def zero_start_lif(tau_rc=0.02, tau_ref=0.002):
    return nengo.LIF(tau_rc=tau_rc, tau_ref=tau_ref,
                     initial_state={"voltage": Choice([0.0])})


# ----------------------------------------------------------------------------------------------
# Reference mirror of the two custom ops, in a chosen precision. This is the algorithm the C++
# kernels implement; it is checked against Nengo here and against the C++ in the host test.
# ----------------------------------------------------------------------------------------------
def mirror(J, dt, tau_rc, tau_ref, v_th, dec_w, syn_tau, dtype):
    """J: (steps, n) neuron input currents. Returns spikes_out (steps, n), filtered (steps, d)."""
    f = dtype
    J = J.astype(f)
    dt, tau_rc, tau_ref, v_th = f(dt), f(tau_rc), f(tau_ref), f(v_th)
    dec_w = dec_w.astype(f)
    steps, n = J.shape
    V = np.zeros(n, f)
    R = np.zeros(n, f)
    spikes = np.zeros((steps, n), f)
    state = np.zeros(dec_w.shape[1], f)
    b = f(-np.expm1(-f(dt) / f(syn_tau)))          # 1 - exp(-dt/tau)
    a = f(1) - b
    out = np.zeros((steps, dec_w.shape[1]), f)
    inv_dt = f(1) / dt
    for k in range(steps):
        R = R - dt
        delta_t = np.clip(dt - R, f(0), dt)
        V = V - (J[k] - V) * np.expm1(-delta_t / tau_rc)
        sp = V > v_th
        spikes[k] = np.where(sp, inv_dt, f(0))
        t_spike = dt + tau_rc * np.log1p(-(V[sp] - v_th) / (J[k][sp] - v_th))
        V = np.where(V < 0, f(0), V)
        V = np.where(sp, f(0), V)
        R[sp] = tau_ref + t_spike
        dec = spikes[k] @ dec_w
        out[k] = state                              # Nengo's one-step synapse delay
        state = a * state + b * dec
    return spikes, out


def c_float(v):
    s = "%.9g" % float(np.float32(v))
    return s if any(c in s for c in ".en") else s + ".0"


def c_floats(arr, per_line=8):
    flat = np.asarray(arr, dtype=np.float32).ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        lines.append("  " + ", ".join(c_float(v) + "f" for v in flat[i:i + per_line]))
    return ",\n".join(lines)


def c_bytes(data, per_line=16):
    return ",\n".join(
        "  " + ", ".join("0x%02x" % b for b in data[i:i + per_line])
        for i in range(0, len(data), per_line))


# ----------------------------------------------------------------------------------------------
# Kernel-level cases (plain Nengo, no converter): each yields Nengo's own intermediate signals.
# ----------------------------------------------------------------------------------------------
def run_case(name, n, dims, dt, tau_rc, tau_ref, syn_tau, steps, max_rates, seed, drive):
    net = nengo.Network(seed=seed)
    with net:
        ens = nengo.Ensemble(n, dims, neuron_type=zero_start_lif(tau_rc, tau_ref),
                             max_rates=max_rates)
        inp = nengo.Node(drive, size_out=dims)
        nengo.Connection(inp, ens, synapse=None)
        out = nengo.Node(size_in=dims)
        conn = nengo.Connection(ens, out, synapse=nengo.Lowpass(syn_tau))
        pJ = nengo.Probe(ens.neurons, "input")
        pS = nengo.Probe(ens.neurons)
        pO = nengo.Probe(out)
    with nengo.Simulator(net, dt=dt, progress_bar=False) as sim:
        sim.run_steps(steps)
    J, S, O = sim.data[pJ], sim.data[pS], sim.data[pO]
    W = sim.data[conn].weights.T                      # (n, dims)
    dec = S @ W                                       # what the synapse receives
    # self-check the mirror against Nengo in float64 before trusting it for anything
    m_sp, m_out = mirror(J, dt, tau_rc, tau_ref, 1.0, W, syn_tau, np.float64)
    assert np.array_equal(m_sp > 0, S > 0), "%s: float64 mirror spike train != Nengo" % name
    assert np.abs(m_out - O).max() < 1e-9, "%s: float64 mirror output != Nengo" % name
    f_sp, f_out = mirror(J, dt, tau_rc, tau_ref, 1.0, W, syn_tau, np.float32)
    flips = int(((f_sp > 0) != (S > 0)).sum())
    print("  %-10s n=%-3d d=%d dt=%-6g steps=%-4d spikes=%-5d | float64 mirror == Nengo (exact) |"
          " float32 mirror: %d spike flips, max|out err| = %.2e"
          % (name, n, dims, dt, steps, int((S > 0).sum()), flips, np.abs(f_out - O).max()))
    return dict(name=name, n=n, dims=dims, dt=dt, tau_rc=tau_rc, tau_ref=tau_ref,
                syn_tau=syn_tau, steps=steps, J=J, spikes=S, W=W, dec=dec, out=O)


def write_kernel_cases(cases):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "kernel_cases.h")
    with open(path, "w") as f:
        f.write("// AUTO-GENERATED by src/make_reference_data.py - do not edit.\n"
                "// Nengo's own per-step signals; the host test replays them through the C++ kernels.\n"
                "#pragma once\n\nstruct KernelCase {\n"
                "  const char* name;\n  int n, dims, steps;\n"
                "  float dt, tau_rc, tau_ref, syn_tau;\n"
                "  const float* J;        // steps x n   neuron input current (Nengo 'input' probe)\n"
                "  const float* spikes;   // steps x n   neuron output, amplitude/dt on a spike\n"
                "  const float* W;        // n x dims    decoders\n"
                "  const float* dec;      // steps x dims what the synapse receives (spikes @ W)\n"
                "  const float* out;      // steps x dims Nengo's filtered output\n};\n\n")
        for c in cases:
            for key in ("J", "spikes", "W", "dec", "out"):
                f.write("static const float %s_%s[] = {\n%s\n};\n\n" % (c["name"], key, c_floats(c[key])))
        f.write("static const KernelCase kCases[] = {\n")
        for c in cases:
            f.write('  {"%s", %d, %d, %d, %s, %s, %s, %s, %s_J, %s_spikes, %s_W, %s_dec, %s_out},\n' % (
                c["name"], c["n"], c["dims"], c["steps"], c_float(c["dt"]) + "f",
                c_float(c["tau_rc"]) + "f", c_float(c["tau_ref"]) + "f", c_float(c["syn_tau"]) + "f",
                *([c["name"]] * 5)))
        f.write("};\nstatic const int kNumCases = %d;\n" % len(cases))
    return path


# ----------------------------------------------------------------------------------------------
# The deployed model: the converter's real output for the two-neuron network.
# ----------------------------------------------------------------------------------------------
def tflite_summary(data):
    m = fb.Model.GetRootAsModel(data, 0)
    sg = m.Subgraphs(0)
    ops, tensors = [], {}
    for i in range(sg.OperatorsLength()):
        op = sg.Operators(i)
        cc = m.OperatorCodes(op.OpcodeIndex()).CustomCode()
        opts = None
        if cc:
            raw = bytes(op.CustomOptionsAsNumpy())
            opts = dict(flexbuffers.Loads(raw))
        ops.append((cc.decode() if cc else "BUILTIN", list(op.InputsAsNumpy()),
                    list(op.OutputsAsNumpy()), opts))
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        buf = m.Buffers(t.Buffer())
        val = (np.frombuffer(bytes(buf.DataAsNumpy()), dtype=np.float32)
               if buf.DataLength() else None)
        tensors[i] = dict(shape=list(t.ShapeAsNumpy()) if t.ShapeLength() else [],
                          has_rank=t.HasRank(), value=val)
    return ops, tensors


def build_device_case(steps):
    dt, tau_rc, tau_ref, syn_tau, v_th = 0.001, 0.02, 0.002, 0.01, 1.0
    model = nengo.Network(label="Two Neurons", seed=7)
    with model:
        neurons = HardwareLIFEnsemble(
            2, dimensions=1, intercepts=Uniform(-0.5, -0.5), max_rates=Uniform(100, 100),
            encoders=[[1], [-1]], label="Sine_Neurons",
            neuron_type=zero_start_lif(tau_rc, tau_ref))
        sin = nengo.Node(lambda t: np.sin(8 * t), label="Input_Node")
        nengo.Connection(sin, neurons, synapse=None)    # a plain Connection's synapse is not converted
        out = nengo.Node(size_in=1, label="Output_Node")
        conn = HardwareConnection(neurons, out, synapse=syn_tau)
        p_in, p_out = nengo.Probe(sin), nengo.Probe(out)
        p_J, p_S = nengo.Probe(neurons.neurons, "input"), nengo.Probe(neurons.neurons)
    with nengo.Simulator(model, dt=dt, progress_bar=False) as sim:
        sim.run_steps(steps)

    path = os.path.join(tempfile.mkdtemp(), "two_neurons.tflite")
    convert_and_inject_complex_dag(sim=sim, network=model, start_nodes=sin,
                                   output_nodes=out, tflite_path=path)
    data = open(path, "rb").read()

    # --- the converted model must contain exactly what Nengo solved
    ops, tensors = tflite_summary(data)
    kinds = [o[0] for o in ops]
    assert kinds == ["BUILTIN", "LIFSpikeLayer", "BUILTIN", "HardwareSynapseLayer"], kinds
    lif, syn = ops[1][3], ops[3][3]
    for got, want in ((lif["tau_rc"], tau_rc), (lif["tau_ref"], tau_ref),
                      (lif["v_threshold"], v_th), (lif["dt"], dt), (syn["tau"], syn_tau),
                      (syn["dt"], dt)):
        assert np.isclose(got, want, rtol=1e-6), (got, want)
    for _, ins, outs, _o in (ops[1], ops[3]):
        assert tensors[outs[0]]["has_rank"] and tensors[outs[0]]["shape"] == tensors[ins[0]]["shape"], \
            "custom-op output must be ranked and match its input shape"
    enc_w, enc_b = tensors[ops[0][1][1]]["value"], tensors[ops[0][1][2]]["value"]
    dec_w = tensors[ops[2][1][1]]["value"]
    gain, enc, bias = sim.data[neurons].gain, sim.data[neurons].encoders, sim.data[neurons].bias
    assert np.allclose(enc_w, (enc * gain[:, None]).ravel(), rtol=1e-6)
    assert np.allclose(enc_b, bias, rtol=1e-6)
    assert np.allclose(dec_w, sim.data[conn].weights.ravel(), rtol=1e-6)

    x = sim.data[p_in][:, 0].astype(np.float32)
    ref = sim.data[p_out][:, 0]
    # exact float32 replay of the converted graph (weights read back out of the .tflite)
    J32 = x[:, None] * enc_w[None, :] + enc_b[None, :]
    sp32, out32 = mirror(J32, dt, tau_rc, tau_ref, v_th, dec_w[:, None].astype(np.float32),
                         syn_tau, np.float32)
    sp64 = sim.data[p_S]
    flips = int(((sp32 > 0) != (sp64 > 0)).sum())
    err = float(np.abs(out32[:, 0] - ref).max())
    print("  deployed   n=2   d=1 dt=0.001  steps=%-4d spikes=%-5d | float32 replay of the .tflite:"
          " %d spike flips, max|out err| vs Nengo = %.2e" % (steps, int((sp64 > 0).sum()), flips, err))
    return data, x, ref, err, flips


def write_device_header(data, x, ref, err, flips):
    os.makedirs(OUT_DIR, exist_ok=True)
    tol = max(1e-3, 10 * err)
    path = os.path.join(OUT_DIR, "two_neurons_ref_data.h")
    with open(path, "w") as f:
        f.write("// AUTO-GENERATED by src/make_reference_data.py - do not edit.\n"
                "#pragma once\n\n"
                "// The converter's real output for the two-neuron network (%d bytes)\n"
                "alignas(16) static const unsigned char kModel[] = {\n%s\n};\n"
                "static const unsigned int kModelLen = %d;\n\n"
                "static const int kNumSteps = %d;\n"
                "// pass if every |device - Nengo| <= kTolerance. A float32 replay of this exact model\n"
                "// deviates from Nengo by at most %.2e with %d spike flips; one wrong spike moves the\n"
                "// output by ~0.8, so any real kernel error is far above this.\n"
                "static const float kTolerance = %sf;\n\n"
                "// Nengo's input node output, one value per timestep\n"
                "static const float kInput[kNumSteps] = {\n%s\n};\n\n"
                "// Nengo's output node value for that input\n"
                "static const float kExpectedOut[kNumSteps] = {\n%s\n};\n"
                % (len(data), c_bytes(data), len(data), len(x), err, flips,
                   c_float(tol), c_floats(x), c_floats(ref)))
    return path


def main():
    print("Kernel-level cases (Nengo ground truth vs float64 / float32 mirrors):")
    cases = [
        run_case("small1d", 2, 1, 0.001, 0.02, 0.002, 0.01, 1000, Uniform(100, 100), 7,
                 lambda t: np.sin(8 * t)),
        run_case("ens2d", 50, 2, 0.001, 0.02, 0.002, 0.005, 800, Uniform(200, 400), 11,
                 lambda t: [0.9 * np.sin(6 * t), 0.8 * np.cos(9 * t)]),
        run_case("slow1d", 20, 1, 0.002, 0.03, 0.004, 0.02, 600, Uniform(50, 200), 5,
                 lambda t: 0.95 * np.sin(5 * t) + 0.3 * np.sin(23 * t)),
    ]
    print("  wrote", write_kernel_cases(cases))
    print("Deployed model (converter output):")
    data, x, ref, err, flips = build_device_case(1000)
    print("  wrote", write_device_header(data, x, ref, err, flips))


if __name__ == "__main__":
    main()
