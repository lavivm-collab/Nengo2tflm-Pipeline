# Energy-Efficient Deployment of Spiking Neural Networks on RISC-V

Master's thesis project by Matan Laviv.

The goal of this project is a low-overhead, hardware-software framework for deploying Spiking
Neural Networks (SNNs) on resource-constrained RISC-V edge devices, without the memory or power
overhead of a traditional OS. This repository holds **Phase 1**: a compiler pipeline that
converts [Nengo](https://www.nengo.ai/) SNN models into a bare-metal-deployable artifact — a
self-contained TensorFlow Lite Micro (`.tflite`) flatbuffer, with all neuron/synapse constants
embedded directly in it — targeting custom hardware LIF/synapse microkernels.

## How it works

Nengo builds SNNs as a graph of `Ensemble`s (populations of spiking neurons) and `Node`s
(inputs/outputs), linked by `Connection`s. The converter ([`src/converter.py`](src/converter.py))
turns that graph into a deployment bundle in three stages:

1. **Topological sort & loop detection** — Kahn's algorithm orders the Nengo DAG. Since TFLM
   cannot route recurrent memory loops as native graph edges, any cycle in the network raises a
   fatal error rather than silently producing a broken model.
2. **Keras model construction** — the sorted graph is rebuilt as a `tf.keras` functional model.
   Nengo objects that expose a `to_keras(sim)` hook (see below) contribute their own Keras layers
   and solved weights (encoders/decoders/biases); everything else passes its tensor through.
   The custom layers emit the real hardware ops (`LIFSpikeLayer`, `HardwareSynapseLayer`)
   directly, each carrying its own solved constants (`tau_rc`, `tau_ref`, `v_threshold`, `tau`,
   and the simulation `dt`) as typed op attrs. The ops are declared once in
   [`src/layers/custom_ops.py`](src/layers/custom_ops.py) via `register_custom_opdefs`, which
   puts the OpDef in TensorFlow's global op registry — enough for Keras tracing, `SavedModel`
   export and TFLite conversion, none of which execute the op, so no TensorFlow kernel exists
   (the real kernels are the TFLM ones on the device). Declaring the constants as OpDef `attr`
   fields is what lets them survive into the final flatbuffer's `custom_options` (a FlexBuffer a
   TFLM kernel can read at `Init()`).
3. **TFLite compilation** — the Keras model is saved as a `SavedModel` and compiled to a
   `.tflite` flatbuffer with `allow_custom_ops=True` and no graph optimizations, so the hardware
   op nodes, their structure, and their embedded per-op constants survive intact for the target
   runtime to load.

### Custom hardware-mapped Nengo objects

- [`HardwareLIFEnsemble`](src/layers/spike_lif.py) (subclasses `nengo.Ensemble`) — emits a
  `Dense` (encoders + gain, as weights/bias) followed by an `LIFSpikeLayer`, whose `call()` emits
  the `LIFSpikeLayer` custom op (the hardware LIF spike/leak/threshold kernel on the device).
- [`HardwareConnection`](src/layers/synapse.py) (subclasses `nengo.Connection`) — emits a `Dense`
  decoder layer, optionally followed by a `SynapseFilterLayer` (emits the `HardwareSynapseLayer`
  custom op, the hardware exponential synaptic filter) when the connection has a synapse with a
  `tau`.

### Example

[`src/two_neurons.py`](src/two_neurons.py) builds a small `Input Node -> HardwareLIFEnsemble(2) ->
HardwareConnection -> Output Node` network, runs a reference Nengo simulation (used to solve
weights and to plot ground-truth spikes/voltage/decoded output), and then calls
`convert_and_inject_complex_dag(...)` to produce `src/dest/two_neurons.tflite`.
[`src/two_neurons_2d.py`](src/two_neurons_2d.py) is the same example with a 2-dimensional
ensemble instead of 1D, verifying the pipeline generalizes beyond scalar representations.

```bash
cd src
python two_neurons.py
```

## Verifying the device kernels against Nengo

[`firmware/`](firmware) holds the device-side C++: the LIF and synapse arithmetic
([`snn_math.h`](firmware/snn_kernels/snn_math.h), no TFLM dependency), the two TFLM kernels that
read their constants from `custom_options` in `Init()`, a kernel-level host test, and an
on-device verification app. Correctness is checked against real Nengo, in three layers:

1. `python src/make_reference_data.py` (run with `PYTHONPATH` set to the repo root and `src`) runs
   Nengo for several networks — including non-default `dt`/taus and a 50-neuron 2-D ensemble —
   and asserts that a float64 NumPy mirror of the kernels reproduces Nengo's spike trains
   exactly. It also asserts the converted `.tflite` contains exactly what Nengo solved (op order,
   constants, weights, tensor shapes), then writes `firmware/generated/` (gitignored).
2. [`firmware/host_test`](firmware/host_test/host_test.cc) replays Nengo's own per-step signals
   through the same `snn_math.h` the device runs, and feeds the parser the real `custom_options`
   bytes from the converted model. It needs only `g++` and the vendored TFLM headers:
   `g++ -std=c++17 -O2 -I<tflm> -I<tflm>/third_party/flatbuffers/include -Ifirmware/snn_kernels
   -Ifirmware/generated firmware/host_test/host_test.cc`.
3. [`firmware/verify_app`](firmware/verify_app/main.cc) runs the converter's real `.tflite` on the
   board for each deployed network (a 2-neuron 1-D model and a 50-neuron 2-D model, so the
   output buffers hold far more than a scalar), replays Nengo's input one `Invoke()` per
   timestep, and prints PASS/FAIL against Nengo's output. [`firmware/vitis`](firmware/vitis)
   creates, builds and runs it on MicroBlaze.

What the kernels reproduce, each pinned against Nengo 4.1 rather than assumed:

- a spike outputs `amplitude / dt`, not `1.0` — the decoders were solved against rates in Hz;
- neurons start at zero voltage — Nengo's default draws `Uniform(0, 1)` initial voltages, which a
  device cannot reproduce, so the reference networks pin the initial state to 0;
- the synapse emits its state *before* absorbing the current input (Nengo's one-timestep delay);
- a refractory period that ends mid-timestep leaves the neuron a partial step to integrate.

Not yet carried by the converter: synapses on plain (non-`Hardware`) `Connection`s, the LIF
`amplitude` and `min_voltage`, and non-default initial neuron state.

## Project layout

```
src/
  converter.py                Nengo -> Keras -> TFLite conversion pipeline
  make_reference_data.py       Nengo ground truth + converted model -> firmware/generated/
  check_fusion.py              Checks the LIF-ensemble fusion pass against real Nengo networks
  two_neurons.py               Example / integration script (1D)
  two_neurons_2d.py            Same example with a 2D ensemble
  layers/
    custom_ops.py              Custom op declarations (OpDefs), one-time registration, op emitters
    spike_lif.py               HardwareLIFEnsemble + LIFSpikeLayer
    synapse.py                  HardwareConnection + SynapseFilterLayer
  dest/                        Generated .tflite output, gitignored
firmware/
  snn_kernels/                 snn_math.h + the TFLM kernels (shared by every target), incl. the fused LIFEnsembleAccel
  accel/                       The LIF accelerator core (HLS), its testbench, scripts, bare-metal board test
  host_test/                   Kernel-level test against Nengo, and the TFLM+accelerator host test
  verify_app/                  On-device PASS/FAIL check (main.cc)
  accel_verify_app/            On-device check of the fused op, software vs accelerator core
  vitis/                       Tcl to create, build and run the MicroBlaze app headlessly
  generated/                   Reference data and model bytes, gitignored
```

## Requirements

- Python 3.12
- `nengo`
- `tensorflow`
- `matplotlib`, `numpy` (for the example script's plots)

No `requirements.txt` exists yet — install the packages above into your environment.

## Status & roadmap

- ✅ **Phase 1 — Compiler pipeline** (this repo): Nengo DAG → Keras → self-describing
  `.tflite` (neuron/synapse constants embedded as custom-op attrs, no separate config file).
- ✅ **Phase 2a — TFLM kernels, verified off-device**: the `LIFSpikeLayer` /
  `HardwareSynapseLayer` kernels (`Init`/`Prepare`/`Invoke`, persistent tensor-arena state, no heap
  allocation) reproduce Nengo spike for spike in the host test.
- ✅ **Phase 2b — On-device verification**: `firmware/verify_app` runs the converter's real
  `.tflite` on the MicroBlaze of the Ultra96-V2 and reproduces Nengo's output for a 2-neuron and a
  50-neuron 2-D network (max error below 1e-6 against a 1e-3 tolerance).
- ✅ **Phase 3a — LIF accelerator in the TFLM flow, verified off-device**: the converter can fuse each ensemble into one
  `LIFEnsembleAccel` op and a kernel runs it on the accelerator core (software or hardware backend); see
  [docs/accel_tflm_integration](docs/accel_tflm_integration/README.md). Board run pending.
- ⏳ **Phase 3b — Microkernel optimization**: RISC-V vector-extension / MMIO-accelerator profiling.

## Constraints for downstream (embedded) implementation

- No dynamic allocation — all per-neuron/per-synapse state must live in the TFLM tensor arena.
- Strict forward-routed DAG — no native recurrent graph edges; time-series state (voltage,
  refractory counters) is tracked inside operator state, not the graph.
- `Invoke` execution loops should stay structured and explicit so blocks can later be swapped for
  RISC-V vector extension (RVV) or MMIO accelerator commands.
- Per-op configuration (`tau_rc`, `tau_ref`, `v_threshold`, `tau`, `dt`) is not passed as a
  separate file — it's read from each op's `custom_options` FlexBuffer at `Init()` time (e.g. via
  `flexbuffers::GetRoot(buffer, length).AsMap()["tau_rc"].AsFloat()`), same as any standard TFLite
  custom op.
