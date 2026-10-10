# Test: board output dumped over UART, compared with Nengo on the PC

**Question.** Does a Nengo network, converted to a `.tflite` and run bare-metal on the Ultra96-V2's
MicroBlaze with our TFLM kernels, produce the same output as Nengo itself?

The earlier on-device check (`firmware/verify_app`) answered this *on the board*: the expected
values were compiled into the program and the MicroBlaze compared them itself, printing only a
summary. This test does the opposite, so the evidence can be inspected:

1. the board computes the outputs and **prints every one of them** over the UART;
2. the text is captured and copied to the PC;
3. a PC script **re-runs Nengo** and compares the board's numbers with Nengo's, value by value.

Nothing is rounded on the way: floats travel as their exact 32-bit patterns in hex.

**Result (2026-10-05): both networks pass.** All 2600 compared values agree with Nengo to within
4e-7 (the pass threshold is 1e-3). Details in [Results](#7-results).

---

## 1. Setup

![Where each piece runs](architecture.svg)

| Where | What runs there | Role in this test |
|---|---|---|
| **PC** (Windows, project `.venv`) | Nengo 4.1, TF 2.10, `converter.py`, `make_reference_data.py`, `compare_device_to_nengo.py` | creates the model and data; at the end compares |
| **Ubuntu VM** | Vitis/Vivado 2022.2 (`xsct`, `mb-g++`, `hw_server`) | builds the ELF, programs the FPGA, loads the program, captures the UART |
| **Ultra96-V2** | PS (A53 runs the FSBL once, DDR4, UART1) and the PL | runs the network; the A53s do not run our code |

**The MicroBlaze.** The FPGA design (`tflmAccel.xsa`, produced in Vivado by the authors of the
original accelerator project) contains a *soft* MicroBlaze CPU built from FPGA logic, with local
memory, and an AXI crossbar to a timer and to the PS's low-power-domain AXI port (`S_AXI_LPD`),
through which the MicroBlaze reaches DDR and the PS UART, plus accelerators this test does not use.
The Vitis *platform* project is only the software view of that design (BSP, address map, FSBL); the
FPGA is programmed from the bitstream each time the test is launched
(`firmware/vitis/run_snn_verify_mb.tcl`).

## 2. What the test does, step by step

```mermaid
sequenceDiagram
    participant PC as PC (Python)
    participant VM as VM (Vitis)
    participant MB as MicroBlaze (board)
    PC->>PC: 1. Nengo run (seeded): input x[t], output y[t]
    PC->>PC: 2. converter -> .tflite;  device_cases.h = model bytes + x[t]
    PC->>VM: 3. scp firmware/ (kernels, app, header)
    VM->>VM: 4. mb-g++ builds snn_verify_mb.elf (model is inside it)
    VM->>MB: 5. JTAG: program FPGA, run FSBL, load ELF, start
    loop every timestep t
        MB->>MB: 6. input tensor = x[t]; Invoke() runs FC, LIF, FC, synapse
        MB->>MB: 7. keep the output bits in RAM
    end
    MB-->>VM: 8. UART: DUMP_BEGIN, one "S t in out" line per step, DUMP_END
    VM-->>PC: 9. scp uart_log.txt
    PC->>PC: 10. re-run Nengo, compare every value, write results/plots
```

Two details worth knowing:

* The outputs are kept in a RAM buffer during the replay and printed **afterwards**, so the slow
  UART printing does not distort the timing measurement.
* The input is dumped too. The PC checks it is bit-for-bit what Nengo produced, which proves the
  data the board replayed is the data Nengo generated (and that the header embedding is intact).

## 3. The networks under test

Both are built by `build_device_case` in
[`src/make_reference_data.py`](../../src/make_reference_data.py) and converted with the real
converter. Each is `Input Node -> HardwareLIFEnsemble -> HardwareConnection (synapse) -> Output Node`,
i.e. four ops in the `.tflite`: `FULLY_CONNECTED, LIFSpikeLayer, FULLY_CONNECTED, HardwareSynapseLayer`.

| name | neurons | dims | steps | seed | max rates | input signal | synapse tau |
|---|---|---|---|---|---|---|---|
| `two_neurons` | 2 | 1 | 1000 | 7 | 100 Hz | `sin(8t)` | 10 ms |
| `ens50_2d` | 50 | 2 | 800 | 11 | 200-400 Hz | `[0.9 sin(6t), 0.8 cos(9t)]` | 5 ms |

`ens50_2d` matters because the LIF layer's output is 50 floats. Before the converter fix that gives
custom-op outputs a real shape, TFLM sized that buffer as a single float, which a 2-neuron network
hid (the 16-byte arena alignment happens to leave room for 4 floats).

Common to both: `dt = 1 ms`, `tau_rc = 20 ms`, `tau_ref = 2 ms`, neurons start at voltage 0
(Nengo's default random initial voltage cannot be reproduced on a device).

## 4. Source code

### 4.1 PC: the network and the data handed to the board

```python
# src/make_reference_data.py - build_device_case(): the Nengo network, run, then converted
model = nengo.Network(label=name, seed=seed)
with model:
    neurons = HardwareLIFEnsemble(
        n, dimensions=dims, max_rates=max_rates, label="Ensemble",
        neuron_type=zero_start_lif(tau_rc, tau_ref), **kwargs)
    src = nengo.Node(drive, size_out=dims, label="Input_Node")
    nengo.Connection(src, neurons, synapse=None)
    out = nengo.Node(size_in=dims, label="Output_Node")
    conn = HardwareConnection(neurons, out, synapse=syn_tau)
    p_in, p_out = nengo.Probe(src), nengo.Probe(out)
with nengo.Simulator(model, dt=dt, progress_bar=False) as sim:
    sim.run_steps(steps)
convert_and_inject_complex_dag(sim=sim, network=model, start_nodes=src,
                               output_nodes=out, tflite_path=path)
data = open(path, "rb").read()          # the flatbuffer, as raw bytes
```

The `.tflite` bytes become a C array that is compiled into the ELF (there is no filesystem on the
board):

```python
def c_bytes(data, per_line=16):
    return ",\n".join("  " + ", ".join("0x%02x" % b for b in data[i:i + per_line])
                      for i in range(0, len(data), per_line))
# written as:  alignas(16) static const unsigned char two_neurons_model[] = { 0x1c, 0x00, ... };
```

### 4.2 Board: replay and dump ([`firmware/verify_app/main.cc`](../../firmware/verify_app/main.cc))

```cpp
timer_rst();
timer_start(NET);
for (int step = 0; step < c.steps; ++step) {
  for (int d = 0; d < c.in_dims; ++d) input->data.f[d] = c.input[step * c.in_dims + d];
  if (interpreter.Invoke() != kTfLiteOk) { /* fail */ }
  for (int d = 0; d < c.out_dims; ++d) {
    const float got = output->data.f[d];
    out_bits[step * c.out_dims + d] = FloatBits(got);     // keep for the dump
    /* ... the board's own tolerance check against kExpected ... */
  }
}
timer_stop(NET);
DumpCase(c);                                              // only now: print everything
```

```cpp
static void DumpCase(const DeviceCase& c) {
  xil_printf("DUMP_BEGIN %s %d %d %d\n\r", c.name, c.steps, c.in_dims, c.out_dims);
  for (int step = 0; step < c.steps; ++step) {
    xil_printf("S %d", step);
    for (int d = 0; d < c.in_dims; ++d)  xil_printf(" %x", FloatBits(c.input[step * c.in_dims + d]));
    for (int d = 0; d < c.out_dims; ++d) xil_printf(" %x", out_bits[step * c.out_dims + d]);
    print("\n\r");
  }
  xil_printf("DUMP_END %s\n\r", c.name);
}
```

`xil_printf` cannot print floats, and a decimal print would round, so each float is sent as its
IEEE-754 bit pattern (`memcpy` into a `uint32_t`) in hex. A line is `S <step> <input> <output>`;
two real lines from [`uart_log.txt`](uart_log.txt), network `two_neurons`:

```
S 499 BF41BDCF BF1F769E      input 0xBF41BDCF = -0.7568 (= sin(8 * 0.5)),  output 0xBF1F769E = -0.6228
S 500 BF4312EA BF1049D5
```

(`xil_printf` prints hex digits in upper case; the parser does not care.)

### 4.3 PC: parse the capture and compare ([`compare_device_to_nengo.py`](compare_device_to_nengo.py))

```python
def bits_to_float32(words):          # hex words -> the float32 values the board computed
    return np.array([struct.unpack("<f", struct.pack("<I", w))[0] for w in words], np.float32)

# per network:
input_matches = np.array_equal(dev["inputs"], float32_to_bits(nengo_in))   # same input, bit for bit
err = np.abs(dev_out - nengo_out)                                          # every step, every output
ok  = input_matches and np.isfinite(dev_out).all() and (err > 1e-3).sum() == 0
```

The script re-runs the same seeded Nengo simulations (`make_reference_data.build_device_cases()`)
as its answer key; it does not read Nengo's results out of the firmware header, so the comparison
is independent of what was compiled into the board.

The pass threshold is `|board - Nengo| <= 1e-3` at every value. It is looser than the actual
agreement (float32 arithmetic differs from Nengo's float64 by ~1e-7) but far below the ~0.1-1.0
output change a single wrong spike causes. The report also states how many values are bit-identical.

## 5. How to reproduce

```bash
# 1. PC: regenerate the data (only needed if the networks change)
PYTHONPATH=".;src" .venv/Scripts/python.exe src/make_reference_data.py

# 2. VM: sync firmware/, then build and run (Vitis IDE must be closed, it locks the workspace)
#    xsct build_snn_verify_mb.tcl        # in Vitis/vitis_scripts, see firmware/vitis/
#    start hw_server, start the UART capture:  cat /dev/ttyUSB1 > uart_log.txt
#    xsct run_snn_verify_mb.tcl

# 3. PC: copy uart_log.txt next to this README, then compare
PYTHONPATH=".;src" .venv/Scripts/python.exe docs/uart_dump_vs_nengo/compare_device_to_nengo.py docs/uart_dump_vs_nengo/uart_log.txt
```

The script exits non-zero if any network fails, and writes next to the log:
`results.md`, `csv/<network>_device_vs_nengo.csv` (every step: input, board, Nengo, error) and
`plots/<network>.png`.

## 6. What this does and does not show

Shows: for these two networks and these inputs, every output value the MicroBlaze computed (float32,
real TFLM, real kernels, real compiler) agrees with Nengo's float64 simulation within the threshold,
across the whole run including the middle, where the neurons spike heavily.

Does not show:
* other inputs, other networks, longer runs, or non-zero initial neuron state;
* the internal signals (spikes, neuron currents): only the final output crosses the UART, because
  TFLM reuses intermediate buffers. Per-stage checks are in `firmware/host_test`;
* timing or energy: this build is `-O0`, caches off, soft-float, running from DDR.

## 7. Results

Captured on 2026-10-05 from the Ultra96-V2 MicroBlaze ([`uart_log.txt`](uart_log.txt), 1800 step
lines), compared on the PC by `compare_device_to_nengo.py` (full table in [`results.md`](results.md),
every step in [`csv/`](csv)).

| network | values compared | input identical to Nengo's | max abs error | mean abs error | over 1e-3 | verdict |
|---|---|---|---|---|---|---|
| `two_neurons` (2 neurons, 1-D) | 1000 | yes | 3.80e-07 | 1.25e-07 | 0 | **PASS** |
| `ens50_2d` (50 neurons, 2-D) | 1600 | yes | 2.84e-07 | 1.04e-07 | 0 | **PASS** |

The comparison is not zeros matching zeros: Nengo's output spans [-1.22, 1.22] and [-0.96, 0.94]
and is non-zero in 983 of 1000 and 1598 of 1600 values, with 631 and 975 values above 0.5.

![two_neurons](plots/two_neurons.png)

![ens50_2d](plots/ens50_2d.png)

**Reading the numbers.**

* The error is **not zero, and should not be**: the board computes in float32 while Nengo runs in
  float64, so the two differ by float32 rounding. The largest error is about 3e-7 for outputs up to
  1.2 (one float32 step at that magnitude is 1.2e-7), and the same size as the error of the float32
  NumPy replay measured on the PC when the data was generated (2.6e-7 and 3.1e-7). Only 55 of 1000
  and 39 of 1600 values are bit-identical to Nengo's float64 value rounded to float32. Measured in
  float32 steps of each value, the median difference is 2 steps and the 99th percentile is about 10
  (the maximum, 16 and 142 steps, occurs where values are near zero and a step is tiny, so the
  absolute error is the meaningful number there). A few float32 steps is what rounding in the
  synapse's filter state and in the decoder sum would be expected to leave; I did not break the error
  down further.
* The board's own on-device check printed `max |device - nengo| = 0.000000`. That figure is the
  error truncated to six decimals, so it only means "below 1e-6"; the table above has the real values.
* The error stays flat over the whole run (see the lower panels). A wrong spike would add a jump to
  the filtered output that then decays over the synapse time constant; there is no such jump.
* It follows that no neuron spiked a step earlier or later than in Nengo, in either network: an
  extra or missing spike changes the output by roughly `w * (1/dt) * (1 - exp(-dt/tau))` with `w` the
  decoder weight of that neuron, which is far above 1e-6. (This is inferred from the output; the board
  does not export spike trains. The host test compares spikes directly.)
* Replay time on the board (excluding the printing): 1,157,571 ticks = 11.9 s for `two_neurons`
  and 16,004,592 ticks = 163.9 s for `ens50_2d` (tick = 10.24 us). The timer register is 24 bits and
  wraps at 16,777,215 ticks (171.8 s); `ens50_2d` is within 5% of that. This build is `-O0`, caches off,
  soft-float, running from DDR, so these are not performance figures.
