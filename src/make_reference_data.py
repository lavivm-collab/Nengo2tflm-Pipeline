"""
Generate the data that proves the TFLM kernels reproduce Nengo.

Everything comes from real Nengo simulations (the ground truth), so the model, the input the
device replays and the output it must produce can never drift apart:

  firmware/generated/device_cases.h          the converter's real .tflite for each deployed network
                                             as a byte array, the input sequence, and Nengo's
                                             output for it (for the on-device check,
                                             firmware/verify_app, and the host test's parsing)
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


def build_device_case(name, n, dims, steps, seed, max_rates, drive, syn_tau, encoders=None,
                      intercepts=None, dt=0.001, tau_rc=0.02, tau_ref=0.002, fuse=False):
    v_th = 1.0
    kwargs = {}
    if encoders is not None:
        kwargs["encoders"] = encoders
    if intercepts is not None:
        kwargs["intercepts"] = intercepts
    model = nengo.Network(label=name, seed=seed)
    with model:
        neurons = HardwareLIFEnsemble(
            n, dimensions=dims, max_rates=max_rates, label="Ensemble",
            neuron_type=zero_start_lif(tau_rc, tau_ref), **kwargs)
        src = nengo.Node(drive, size_out=dims, label="Input_Node")
        nengo.Connection(src, neurons, synapse=None)    # a plain Connection's synapse is not converted
        out = nengo.Node(size_in=dims, label="Output_Node")
        conn = HardwareConnection(neurons, out, synapse=syn_tau)
        p_in, p_out = nengo.Probe(src), nengo.Probe(out)
        p_S = nengo.Probe(neurons.neurons)
    with nengo.Simulator(model, dt=dt, progress_bar=False) as sim:
        sim.run_steps(steps)

    path = os.path.join(tempfile.mkdtemp(), name + ".tflite")
    convert_and_inject_complex_dag(sim=sim, network=model, start_nodes=src,
                                   output_nodes=out, tflite_path=path, fuse_ensembles=fuse)
    data = open(path, "rb").read()

    # --- the converted model must contain exactly what Nengo solved
    ops, tensors = tflite_summary(data)
    kinds = [o[0] for o in ops]
    if fuse:
        assert kinds == ["LIFEnsembleAccel"], kinds
        opts = ops[0][3]
        for key, want in (("tau_rc", tau_rc), ("tau_ref", tau_ref), ("v_threshold", v_th), ("dt", dt),
                          ("tau", syn_tau)):
            assert np.isclose(opts[key], want, rtol=1e-6), (key, opts[key], want)
        fin, fout = ops[0][1], ops[0][2][0]
        assert tensors[fout]["has_rank"] and tensors[fout]["shape"] == [1, dims], tensors[fout]["shape"]
        enc_w, enc_b, dec_w = (tensors[fin[1]]["value"], tensors[fin[2]]["value"], tensors[fin[3]]["value"])
    else:
        assert kinds == ["BUILTIN", "LIFSpikeLayer", "BUILTIN", "HardwareSynapseLayer"], kinds
        lif, syn = ops[1][3], ops[3][3]
        for got, want in ((lif["tau_rc"], tau_rc), (lif["tau_ref"], tau_ref),
                          (lif["v_threshold"], v_th), (lif["dt"], dt), (syn["tau"], syn_tau),
                          (syn["dt"], dt)):
            assert np.isclose(got, want, rtol=1e-6), (got, want)
        for _, ins, outs, _o in (ops[1], ops[3]):
            assert tensors[outs[0]]["has_rank"] and tensors[outs[0]]["shape"] == tensors[ins[0]]["shape"],                 "custom-op output must be ranked and match its input shape"
        # the LIF output is one value per neuron, the synapse output one per dimension
        assert tensors[ops[1][2][0]]["shape"] == [1, n], tensors[ops[1][2][0]]["shape"]
        assert tensors[ops[3][2][0]]["shape"] == [1, dims], tensors[ops[3][2][0]]["shape"]
        enc_w, enc_b = tensors[ops[0][1][1]]["value"], tensors[ops[0][1][2]]["value"]
        dec_w = tensors[ops[2][1][1]]["value"]
    gain, enc, bias = sim.data[neurons].gain, sim.data[neurons].encoders, sim.data[neurons].bias
    assert np.allclose(enc_w, (enc * gain[:, None]).ravel(), rtol=1e-6)      # (n, dims)
    assert np.allclose(enc_b, bias, rtol=1e-6)
    assert np.allclose(dec_w, sim.data[conn].weights.ravel(), rtol=1e-6)     # (dims, n)

    x = sim.data[p_in].astype(np.float32)                                    # (steps, dims)
    ref = sim.data[p_out]                                                    # (steps, dims)
    # exact float32 replay of the converted graph (weights read back out of the .tflite)
    J32 = x @ enc_w.reshape(n, dims).T + enc_b[None, :]
    sp32, out32 = mirror(J32, dt, tau_rc, tau_ref, v_th,
                         dec_w.reshape(dims, n).T.astype(np.float32), syn_tau, np.float32)
    sp64 = sim.data[p_S]
    flips = int(((sp32 > 0) != (sp64 > 0)).sum())
    err = float(np.abs(out32 - ref).max())
    print("  %-11s n=%-3d d=%d dt=%-6g steps=%-4d spikes=%-5d | float32 replay of the .tflite:"
          " %d spike flips, max|out err| vs Nengo = %.2e"
          % (name, n, dims, dt, steps, int((sp64 > 0).sum()), flips, err))
    return dict(name=name, data=data, x=x, ref=ref, err=err, flips=flips, n=n, dims=dims, spikes=int((sp64 > 0).sum()),
                steps=steps, dt=dt, tau_rc=tau_rc, tau_ref=tau_ref, v_th=v_th, syn_tau=syn_tau)


def write_device_header(cases, filename="device_cases.h", array="kDeviceCases", count="kNumDeviceCases"):
    """filename/array/count let a second set of cases (the fused models) sit beside the first without clashes."""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    with open(path, "w") as f:
        f.write("// AUTO-GENERATED by src/make_reference_data.py - do not edit.\n"
                "// The converter's real .tflite for each deployed network, the input Nengo's input node\n"
                "// produced, and Nengo's output node value for it. The on-device app replays each one.\n"
                "#pragma once\n\n"
                "#ifndef SNN_DEVICE_CASE_DEFINED\n#define SNN_DEVICE_CASE_DEFINED\n"
                "struct DeviceCase {\n"
                "  const char* name;\n"
                "  const unsigned char* model;   // 16-byte aligned, as TFLM requires\n"
                "  unsigned int model_len;\n"
                "  int steps, neurons, in_dims, out_dims;\n"
                "  float tau_rc, tau_ref, v_threshold, dt, syn_tau;   // what the model must carry\n"
                "  float tolerance;       // pass if every |device - Nengo| <= tolerance\n"
                "  const float* input;    // steps x in_dims\n"
                "  const float* expected; // steps x out_dims\n};\n#endif\n\n")
        for c in cases:
            c["tol"] = max(1e-3, 10 * c["err"])
            f.write("// %s: %d bytes. A float32 replay of this exact model deviates from Nengo by at most\n"
                    "// %.2e with %d spike flips; one wrong spike moves the output by far more than the\n"
                    "// tolerance, so any real kernel error is well above it.\n"
                    "alignas(16) static const unsigned char %s_model[] = {\n%s\n};\n"
                    "static const float %s_input[] = {\n%s\n};\n"
                    "static const float %s_expected[] = {\n%s\n};\n\n"
                    % (c["name"], len(c["data"]), c["err"], c["flips"], c["name"],
                       c_bytes(c["data"]), c["name"], c_floats(c["x"]), c["name"],
                       c_floats(c["ref"])))
        f.write("static const DeviceCase %s[] = {\n" % array)
        for c in cases:
            f.write('  {"%s", %s_model, %d, %d, %d, %d, %d, %sf, %sf, %sf, %sf, %sf, %sf, %s_input, %s_expected},\n'
                    % (c["name"], c["name"], len(c["data"]), c["steps"], c["n"], c["dims"],
                       c["dims"], c_float(c["tau_rc"]), c_float(c["tau_ref"]), c_float(c["v_th"]),
                       c_float(c["dt"]), c_float(c["syn_tau"]), c_float(c["tol"]),
                       c["name"], c["name"]))
        f.write("};\nstatic const int %s = %d;\n" % (count, len(cases)))
    return path


def build_device_cases(fuse=False):
    """The networks deployed on the board. Also used by docs/uart_dump_vs_nengo to re-run the
    same Nengo simulations on the PC (the seeds make the runs identical).
    fuse=True converts the same networks with the LIF-ensemble fusion (one LIFEnsembleAccel op each)."""
    print("Deployed models (converter output%s):" % (", fused" if fuse else ""))
    pre = "fused_" if fuse else ""
    cases = [
        build_device_case(pre + "two_neurons", 2, 1, 1000, 7, Uniform(100, 100),
                          lambda t: np.sin(8 * t), 0.01, encoders=[[1], [-1]],
                          intercepts=Uniform(-0.5, -0.5), fuse=fuse),
        # 50 neurons, 2-D: the LIF output is 50 floats, far past the 4 that fit in a scalar-sized
        # buffer, so this exercises the output-buffer sizing on the device
        build_device_case(pre + "ens50_2d", 50, 2, 800, 11, Uniform(200, 400),
                          lambda t: [0.9 * np.sin(6 * t), 0.8 * np.cos(9 * t)], 0.005, fuse=fuse),
    ]
    if fuse:
        # the accelerator core takes up to 32 neurons: a full-size ensemble in several dimensions
        cases.append(build_device_case(
            "fused_ens32_4d", 32, 4, 600, 13, Uniform(150, 350),
            lambda t: [0.8 * np.sin(5 * t), 0.7 * np.cos(7 * t), 0.6 * np.sin(11 * t), 0.5 * np.cos(3 * t)],
            0.01, fuse=True))
    return cases


# (name suffix, neurons, dims, steps, seed, dt, tau_rc, tau_ref, synapse tau): a spread of ensemble sizes up to the core's capacity
# (32 neurons x 128 dims), odd sizes that are not multiples of the core's unroll factor, and non-default time constants.
SWEEP = [
    (1, 1, 400, 21, 0.001, 0.02, 0.002, 0.01), (4, 1, 400, 22, 0.001, 0.02, 0.002, 0.01),
    (7, 3, 300, 23, 0.001, 0.02, 0.002, 0.01), (8, 2, 300, 24, 0.001, 0.02, 0.002, 0.005),
    (16, 3, 300, 25, 0.001, 0.02, 0.002, 0.01), (31, 5, 250, 26, 0.001, 0.02, 0.002, 0.01),
    (32, 1, 300, 27, 0.001, 0.02, 0.002, 0.01), (32, 2, 250, 28, 0.001, 0.02, 0.002, 0.02),
    (24, 8, 200, 29, 0.001, 0.02, 0.002, 0.01), (32, 16, 150, 30, 0.001, 0.02, 0.002, 0.01),
    (16, 32, 150, 31, 0.001, 0.02, 0.002, 0.01), (8, 64, 120, 32, 0.001, 0.02, 0.002, 0.01),
    (32, 64, 80, 33, 0.001, 0.02, 0.002, 0.01), (2, 128, 60, 34, 0.001, 0.02, 0.002, 0.01),
    (32, 128, 40, 35, 0.001, 0.02, 0.002, 0.01), (20, 4, 300, 36, 0.002, 0.03, 0.004, 0.02),
]


def build_sweep_cases():
    """Fused models over a variety of sizes.

    Encoders: neuron i points mostly along axis (i // 2) % d, with the sign alternating, plus a small dense random part so that
    every weight of the matrix is non-zero (a wrong stride or a wrong dimension in the hardware would change the output).
    Input: every dimension is a sine that completes 1.5 + 0.5 k cycles during the run (so the neurons really fire even in a run
    of a few dozen steps), amplitude 0.8 on the first 16 dimensions and 0.05 on the others."""
    print("Sweep models (converter output, fused):")
    cases = []
    for n, d, steps, seed, dt, tau_rc, tau_ref, syn in SWEEP:
        rng = np.random.RandomState(seed)
        enc = 0.1 * rng.randn(n, d) / np.sqrt(d)
        for i in range(n):
            enc[i, (i // 2) % d] += 0.9 * (1 if i % 2 == 0 else -1)
        k = np.arange(d)
        w = 2 * np.pi * (1.5 + 0.5 * k) / (steps * dt)
        ph = 0.7 * k
        amp = np.where(k < 16, 0.8, 0.05)
        cases.append(build_device_case("n%d_d%d" % (n, d), n, d, steps, seed, Uniform(100, 240),
                                       (lambda w, ph, amp: lambda t: amp * np.sin(w * t + ph))(w, ph, amp), syn,
                                       encoders=enc, dt=dt, tau_rc=tau_rc, tau_ref=tau_ref, fuse=True))
    return cases


def main():
    if "--sweep" in sys.argv:
        cases = build_sweep_cases()
        print("  wrote", write_device_header(cases, "sweep_cases.h", "kSweepCases", "kNumSweepCases"))
        return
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
    print("  wrote", write_device_header(build_device_cases()))
    print("  wrote", write_device_header(build_device_cases(fuse=True), "fused_cases.h", "kFusedCases",
                                        "kNumFusedCases"))


if __name__ == "__main__":
    main()
