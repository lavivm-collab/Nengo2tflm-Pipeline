"""
Nengo ground truth for the LIF accelerator core (firmware/accel/lif_accel.cpp).

Writes firmware/generated/accel_cases.h, which the C-simulation testbench
(firmware/accel/lif_accel_tb.cpp) replays through the core one timestep per call. For each case it
holds everything the core receives (input, scaled encoders, bias, decoders and the neuron/synapse
constants) and everything Nengo produced for it (spikes, voltages, decoded value, filtered output).

Unlike make_reference_data.py this does not go through the converter: the core is fed the weights
the way a driver would, straight from Nengo's solved parameters.

Run from the repo root:  PYTHONPATH=.;src python src/make_accel_reference_data.py
"""
import os

import numpy as np
import nengo
from nengo.dists import Uniform

import make_reference_data as mrd          # c_float(s), zero_start_lif, OUT_DIR

NEURONS_CAPACITY = 32                      # what the core was built for
MAX_DIM = 128


def run_accel_case(name, n, dims, dt, tau_rc, tau_ref, syn_tau, steps, max_rates, seed, drive,
                   **ens_kwargs):
    """syn_tau=None means no synapse on the output connection (Nengo passes the value straight on)."""
    assert n <= NEURONS_CAPACITY and dims <= MAX_DIM
    net = nengo.Network(seed=seed)
    with net:
        ens = nengo.Ensemble(n, dims, neuron_type=mrd.zero_start_lif(tau_rc, tau_ref),
                             max_rates=max_rates, **ens_kwargs)
        inp = nengo.Node(drive, size_out=dims)
        nengo.Connection(inp, ens, synapse=None)
        out = nengo.Node(size_in=dims)
        conn = nengo.Connection(ens, out, synapse=None if syn_tau is None else nengo.Lowpass(syn_tau))
        p_in = nengo.Probe(inp)
        p_v = nengo.Probe(ens.neurons, "voltage")
        p_s = nengo.Probe(ens.neurons)
        p_o = nengo.Probe(out)
    with nengo.Simulator(net, dt=dt, progress_bar=False) as sim:
        sim.run_steps(steps)

    x, V, S, O = (sim.data[p] for p in (p_in, p_v, p_s, p_o))
    enc = sim.data[ens].scaled_encoders                 # (n, dims), the neuron gain is already in it
    bias = sim.data[ens].bias                           # (n,)
    W = sim.data[conn].weights                          # (dims, n)
    dec = S @ W.T                                       # (steps, dims): spikes times decoders, no synapse
    assert np.isclose(S.max(), 1.0 / dt), "a spike must be amplitude/dt"
    print("  %-12s n=%-3d dims=%-2d dt=%-6g steps=%-4d spikes=%-5d synapse=%s"
          % (name, n, dims, dt, steps, int((S > 0).sum()), syn_tau))
    return dict(name=name, n=n, dims=dims, steps=steps, dt=dt, tau_rc=tau_rc, tau_ref=tau_ref,
                tau_syn=0.0 if syn_tau is None else syn_tau,
                x=x, enc=enc, bias=bias, dec=W, spikes=S, voltage=V, decoded=dec, out=O)


def run_feedback_case(name, n, dims, dt, tau_rc, tau_ref, syn_tau, tau_fb, steps, max_rates, seed, drive,
                      fb_matrix, input_gain=1.0, out_function=None, check_mirror=True):
    """An ensemble with a recurrent connection to itself: synapse tau_fb, linear transform fb_matrix.

    The core closes this loop itself (feedback=1): decoders_fb holds the recurrent weights. out_function makes the
    output decode something else than the recurrent connection, which only works with fb_transform=1.
    """
    assert n <= NEURONS_CAPACITY and dims <= MAX_DIM
    net = nengo.Network(seed=seed)
    with net:
        ens = nengo.Ensemble(n, dims, neuron_type=mrd.zero_start_lif(tau_rc, tau_ref), max_rates=max_rates)
        inp = nengo.Node(drive, size_out=dims)
        nengo.Connection(inp, ens, synapse=None, transform=input_gain)
        rec = nengo.Connection(ens, ens, synapse=nengo.Lowpass(tau_fb), transform=fb_matrix)
        out = nengo.Node(size_in=dims)
        kwargs = {} if out_function is None else {"function": out_function}
        conn = nengo.Connection(ens, out, synapse=nengo.Lowpass(syn_tau), **kwargs)
        p_in = nengo.Probe(inp)
        p_v = nengo.Probe(ens.neurons, "voltage")
        p_s = nengo.Probe(ens.neurons)
        p_o = nengo.Probe(out)
    with nengo.Simulator(net, dt=dt, progress_bar=False) as sim:
        sim.run_steps(steps)

    x = sim.data[p_in] * input_gain                      # what reaches the ensemble from outside
    V, S, O = (sim.data[p] for p in (p_v, p_s, p_o))
    enc = sim.data[ens].scaled_encoders
    bias = sim.data[ens].bias
    W = sim.data[conn].weights                           # (dims, n) output decoders
    W_fb = sim.data[rec].weights                         # (dims, n) recurrent decoders, transform included
    dec = S @ W.T

    if check_mirror:
        # Prove that the exported matrices and the read-then-update order really are what Nengo did: a float64
        # NumPy copy of "x = input + state; spikes; state = lowpass(state, W_fb spikes)" must give Nengo's spikes.
        neuron = ens.neuron_type
        v, r, s = np.zeros(n), np.zeros(n), np.zeros(n)
        state = np.zeros(dims)
        b = -np.expm1(-dt / tau_fb)
        for k in range(steps):
            neuron.step(dt, enc @ (x[k] + state) + bias, s, voltage=v, refractory_time=r)
            state = state + b * (W_fb @ s - state)
            assert np.array_equal(s > 0, S[k] > 0), "%s: mirror differs from Nengo at step %d" % (name, k)

    print("  %-12s n=%-3d dims=%-2d dt=%-6g steps=%-4d spikes=%-5d tau_fb=%-5g max|out|=%.2f"
          % (name, n, dims, dt, steps, int((S > 0).sum()), tau_fb, np.abs(O).max()))
    return dict(name=name, n=n, dims=dims, steps=steps, dt=dt, tau_rc=tau_rc, tau_ref=tau_ref, tau_syn=syn_tau,
                tau_fb=tau_fb, same_function=int(out_function is None and np.allclose(fb_matrix, np.eye(dims))),
                x=x, enc=enc, bias=bias, dec=W, dec_fb=W_fb, spikes=S, voltage=V, decoded=dec, out=O)


def feedback_cases(float32):
    check = not float32                                  # the mirror is float64
    kick = lambda t: [1.0, 0.0] if t < 0.1 else [0.0, 0.0]
    w = 2 * np.pi * 1.0                                  # 1 Hz oscillator
    tau = 0.1
    ring = 0.9 * np.roll(np.eye(5), 1, axis=0)           # dim i feeds dim i+1: not symmetric, 5 is not a multiple of 4
    return [
        # holds a value: recurrent function x, output x (fb_transform 0 and 1 must both work)
        run_feedback_case("integrator", 32, 1, 0.001, 0.02, 0.002, 0.01, tau, 1500, Uniform(200, 400), 21,
                          lambda t: 1.0 if t < 0.5 else (0.0 if t < 1.0 else -1.0), np.eye(1),
                          input_gain=1.0 * tau * 10, check_mirror=check),
        # output x^2 while the loop carries x: only the separate feedback matrix (fb_transform=1) is right
        run_feedback_case("int_square", 32, 1, 0.001, 0.02, 0.002, 0.01, tau, 1500, Uniform(200, 400), 23,
                          lambda t: 1.0 if t < 0.5 else (0.0 if t < 1.0 else -1.0), np.eye(1),
                          out_function=lambda v: v ** 2, check_mirror=check),
        # each dimension drives the other with opposite signs: a transposed matrix turns it the wrong way
        run_feedback_case("oscillator", 32, 2, 0.001, 0.02, 0.002, 0.01, tau, 1500, Uniform(200, 400), 25,
                          kick, np.array([[1.0, -w * tau], [w * tau, 1.0]]), check_mirror=check),
        run_feedback_case("ring5d", 30, 5, 0.001, 0.02, 0.002, 0.01, 0.05, 800, Uniform(150, 350), 27,
                          lambda t: [0.8, 0, 0, 0, 0] if t < 0.1 else [0, 0, 0, 0, 0], ring, check_mirror=check),
    ]


def write_header(cases, filename="accel_cases.h", fb_cases=()):
    os.makedirs(mrd.OUT_DIR, exist_ok=True)
    path = os.path.join(mrd.OUT_DIR, filename)
    with open(path, "w") as f:
        f.write("// AUTO-GENERATED by src/make_accel_reference_data.py - do not edit.\n"
                "// Nengo ground truth for the accelerator core, replayed by firmware/accel/lif_accel_tb.cpp.\n"
                "#pragma once\n\nstruct AccelCase {\n"
                "  const char* name;\n  int n, dims, steps;\n"
                "  float dt, tau_rc, tau_ref;\n"
                "  float tau_syn;          // 0 = no synapse on the output\n"
                "  const float* x;         // steps x dims  input node value per timestep\n"
                "  const float* enc;       // n x dims      scaled encoders (gain included), row-major\n"
                "  const float* bias;      // n\n"
                "  const float* dec;       // dims x n      decoders, row-major\n"
                "  const float* spikes;    // steps x n     0 or amplitude/dt\n"
                "  const float* voltage;   // steps x n     voltage after the step\n"
                "  const float* decoded;   // steps x dims  spikes times decoders (before the synapse)\n"
                "  const float* out;       // steps x dims  Nengo's output node value (after the synapse)\n};\n\n")
        for c in cases:
            for key in ("x", "enc", "bias", "dec", "spikes", "voltage", "decoded", "out"):
                f.write("static const float %s_%s[] = {\n%s\n};\n\n"
                        % (c["name"], key, mrd.c_floats(c[key])))
        f.write("static const AccelCase kAccelCases[] = {\n")
        for c in cases:
            f.write('  {"%s", %d, %d, %d, %s, %s, %s, %s, %s},\n' % (
                c["name"], c["n"], c["dims"], c["steps"], mrd.c_float(c["dt"]) + "f",
                mrd.c_float(c["tau_rc"]) + "f", mrd.c_float(c["tau_ref"]) + "f",
                mrd.c_float(c["tau_syn"]) + "f",
                ", ".join("%s_%s" % (c["name"], k) for k in
                          ("x", "enc", "bias", "dec", "spikes", "voltage", "decoded", "out"))))
        f.write("};\nstatic const int kNumAccelCases = %d;\n" % len(cases))
        # Recurrent cases live in their own list, so programs that loop over kAccelCases (the board test) are
        # unaffected: they run with the core's feedback switched off.
        if fb_cases:
            f.write("\nstruct AccelFbCase {\n  AccelCase base;\n"
                    "  float tau_fb;            // synapse of the recurrent connection\n"
                    "  int same_function;       // 1 = the loop carries exactly what is output (fb_transform 0 is valid)\n"
                    "  const float* dec_fb;     // dims x n  recurrent decoders, row-major, transform included\n};\n\n")
            keys = ("x", "enc", "bias", "dec", "spikes", "voltage", "decoded", "out")
            for c in fb_cases:
                for key in keys + ("dec_fb",):
                    f.write("static const float %s_%s[] = {\n%s\n};\n\n"
                            % (c["name"], key, mrd.c_floats(c[key])))
            f.write("static const AccelFbCase kAccelFbCases[] = {\n")
            for c in fb_cases:
                f.write('  {{"%s", %d, %d, %d, %s, %s, %s, %s, %s}, %s, %d, %s_dec_fb},\n' % (
                    c["name"], c["n"], c["dims"], c["steps"], mrd.c_float(c["dt"]) + "f",
                    mrd.c_float(c["tau_rc"]) + "f", mrd.c_float(c["tau_ref"]) + "f",
                    mrd.c_float(c["tau_syn"]) + "f", ", ".join("%s_%s" % (c["name"], k) for k in keys),
                    mrd.c_float(c["tau_fb"]) + "f", c["same_function"], c["name"]))
            f.write("};\nstatic const int kNumAccelFbCases = %d;\n" % len(fb_cases))
    return path


def main():
    # NENGO_FLOAT32=1 runs Nengo itself in 32-bit precision (nengo.rc), the like-for-like reference for a
    # float32 core; the default float64 run shows how far float32 hardware deviates from Nengo as usually run.
    float32 = os.environ.get("NENGO_FLOAT32") == "1"
    if float32:
        nengo.rc.set("precision", "bits", "32")
    print("Accelerator cases (Nengo ground truth, %s):" % ("float32" if float32 else "float64"))
    cases = [
        # same network as the device test: 2 neurons, 1-D
        run_accel_case("two_neurons", 2, 1, 0.001, 0.02, 0.002, 0.01, 1000, Uniform(100, 100), 7,
                       lambda t: np.sin(8 * t), encoders=[[1], [-1]], intercepts=Uniform(-0.5, -0.5)),
        # the core's full width: 32 neurons, 2-D
        run_accel_case("ens32_2d", 32, 2, 0.001, 0.02, 0.002, 0.005, 600, Uniform(200, 400), 11,
                       lambda t: [0.9 * np.sin(6 * t), 0.8 * np.cos(9 * t)]),
        # dt = 2 ms: a spike is 500, not 1000 (the old hardcoded value), and the filter coefficient changes
        run_accel_case("slow_dt", 20, 1, 0.002, 0.03, 0.004, 0.02, 600, Uniform(50, 200), 5,
                       lambda t: 0.95 * np.sin(5 * t) + 0.3 * np.sin(23 * t)),
        # no synapse: the output must equal the decoded value of the same step
        run_accel_case("no_synapse", 16, 1, 0.001, 0.02, 0.002, None, 500, Uniform(100, 300), 3,
                       lambda t: 0.9 * np.sin(5 * t)),
        # neuron count (30) and dimension count (5) that are not multiples of the unroll factor 4
        run_accel_case("ens30_5d", 30, 5, 0.001, 0.02, 0.002, 0.01, 500, Uniform(150, 350), 13,
                       lambda t: [0.8 * np.sin(3 * t), 0.7 * np.cos(4 * t), 0.6 * np.sin(5 * t + 1),
                                  0.5 * np.cos(6 * t), 0.4 * np.sin(7 * t)]),
    ]
    print("Recurrent cases:")
    fb = feedback_cases(float32)
    print("  wrote", write_header(cases, "accel_cases_f32.h" if float32 else "accel_cases.h", fb))


if __name__ == "__main__":
    main()
