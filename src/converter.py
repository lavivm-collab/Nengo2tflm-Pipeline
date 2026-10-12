import os
import tempfile
import shutil
from collections import deque
from typing import List, Union, Dict, Deque, TypeVar
import nengo
import numpy as np
import tensorflow as tf
from flatbuffers import flexbuffers
from tensorflow.lite.python import schema_py_generated as schema
from tensorflow.lite.tools import flatbuffer_utils

# A component of the Nengo DAG we compile: either a population of neurons or an
# input/output port. Used throughout instead of repeating the Union inline, which had
# already drifted inconsistent (some signatures wrote it as Union[Node, Ensemble] instead).
NengoGraphObject = Union[nengo.Ensemble, nengo.Node]


# =====================================================================
# STAGE 1: GRAPH TOPOLOGY & LOOP VALIDATION
# =====================================================================

def topological_sort_and_detect_loops(network: nengo.Network) -> List[NengoGraphObject]:
    """
    Performs a topological sort on Nengo network components using Kahn's Algorithm.
    Protects the deployment target by aborting if an un-routable recurrent cycle is detected.
    """
    all_objects: List[NengoGraphObject] = network.all_ensembles + network.all_nodes
    adj: Dict[NengoGraphObject, List[nengo.Connection]] = {obj: [] for obj in all_objects}
    in_degree: Dict[NengoGraphObject, int] = {obj: 0 for obj in all_objects}

    # Build adjacency listing and track entry degrees
    for conn in network.all_connections:
        adj[conn.pre].append(conn)
        in_degree[conn.post] += 1

    # Queue root independent components (nodes/ensembles with 0 incoming dependencies).
    # deque + popleft() keeps this an O(1)-per-pop FIFO queue; list + pop(0) would be O(n)
    # per pop (shifts every remaining element), making the whole sort O(n^2).
    queue: Deque[NengoGraphObject] = deque(obj for obj, deg in in_degree.items() if deg == 0)
    execution_order: List[NengoGraphObject] = []

    while queue:
        curr = queue.popleft()
        execution_order.append(curr)

        for conn in adj[curr]:
            neighbor = conn.post
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    # If sorted component count doesn't match network total, a loop exists
    if len(execution_order) != len(all_objects):
        problematic_nodes: List[str] = [str(obj.label) for obj, deg in in_degree.items() if deg > 0]
        raise ValueError(
            f"\n[FATAL ERROR] Recurrent Loop Detected in Nengo Network!\n"
            f"TensorFlow Lite Micro cannot compile recurrent memory loops.\n"
            f"The following components are locked in a cycle: {problematic_nodes}\n"
        )

    return execution_order


# =====================================================================
# STAGE 2: Keras Structural Model Builder
# =====================================================================

_T = TypeVar("_T")


def _single_or_list(items: List[_T]) -> Union[_T, List[_T]]:
    """
    Keras's Model(inputs=..., outputs=...) treats a length-1 list differently from a
    bare tensor, so both call sites need to unwrap down to the single item when there's
    only one - this names that check once instead of repeating it per call site.
    """
    return items[0] if len(items) == 1 else items


def build_keras_model_from_nengo(
        sim: nengo.Simulator,
        network: nengo.Network,
        start_nodes: Union[nengo.Node, List[nengo.Node]],
        output_nodes: Union[NengoGraphObject, List[NengoGraphObject]],
        sorted_nodes: List[NengoGraphObject]
) -> tf.keras.Model:
    """
    Parses a validated Nengo DAG and compiles it sequentially into an executable
    TensorFlow Functional Keras Model.
    """
    start_list = start_nodes if isinstance(start_nodes, list) else [start_nodes]
    output_list = output_nodes if isinstance(output_nodes, list) else [output_nodes]

    tensor_map: Dict[NengoGraphObject, tf.Tensor] = {}
    input_tensors: List[tf.Tensor] = []

    # 1. Instantiate Network Entry Ports
    for node in start_list:
        shape = (int(node.size_out),) if hasattr(node, 'size_out') else (1,)
        clean_name = (node.label or f"Input_{id(node)}").replace(" ", "_")
        inp = tf.keras.Input(shape=shape, name=f"Input_{clean_name}")
        input_tensors.append(inp)
        tensor_map[node] = inp

    print(f"[Model Builder] Instantiated {len(input_tensors)} network inputs.")

    # 2. Route Signals Sequentially via Topologically Sorted Elements
    for obj in sorted_nodes:
        if obj in start_list:
            continue

        incoming_conns = [c for c in network.all_connections if c.post == obj]
        if not incoming_conns:
            continue

        branch_outputs: List[tf.Tensor] = []
        for conn in incoming_conns:
            src_tensor = tensor_map.get(conn.pre)
            if src_tensor is None:
                # Should be unreachable given a valid topological order - every predecessor
                # is visited before its successors, so it should already be in tensor_map.
                # Failing loudly here beats silently dropping this branch (and potentially
                # cascading into dropping obj's own successors too) if that guarantee is
                # ever violated by a bug elsewhere.
                raise RuntimeError(
                    f"Internal error: no tensor found for '{str(conn.pre.label)}', "
                    f"predecessor of '{str(obj.label)}', despite processing in "
                    f"topological order. This indicates a bug in the graph walk."
                )

            # If the connection defines custom hardware compilation hooks, apply them.
            # to_keras() returns layers that are already built and weighted.
            if hasattr(conn, 'to_keras'):
                x = src_tensor
                for layer in conn.to_keras(sim):
                    x = layer(x)
                branch_outputs.append(x)
            else:
                branch_outputs.append(src_tensor)

        # Manage structural path convergence (ResNet-style parallel tracking sum)
        if len(branch_outputs) > 1:
            total_input = tf.keras.layers.Add(name=f"ResNet_Sum_{str(obj.label).replace(' ', '_')}")(branch_outputs)
        else:
            total_input = branch_outputs[0]

        # Execute structural translation logic on destination objects.
        # to_keras() returns layers that are already built and weighted.
        if hasattr(obj, 'to_keras'):
            x = total_input
            for layer in obj.to_keras(sim):
                x = layer(x)
            tensor_map[obj] = x
        else:
            tensor_map[obj] = total_input

    # 3. Standardize Final Output Terminals for Clean Netron Visualization Diagrams
    final_outputs = []
    for node in output_list:
        if node in tensor_map:
            clean_name = (node.label or f"Output_{id(node)}").replace(" ", "_")
            # Clear ambiguous trailing names by nesting the final tensor in an identity mapping
            renamed_terminal = tf.keras.layers.Activation('linear', name=clean_name)(tensor_map[node])
            final_outputs.append(renamed_terminal)

    return tf.keras.Model(
        inputs=_single_or_list(input_tensors),
        outputs=_single_or_list(final_outputs)
    )


# =====================================================================
# STAGE 3: TFLITE COMPILATION
# =====================================================================

def _give_custom_op_outputs_a_shape(tflite_model: bytes) -> bytes:
    """
    The converter cannot infer shapes through an op with no registered shape function, so it
    writes every custom-op result as an unranked tensor (has_rank=False, shape=[]). TFLM ignores
    has_rank and sizes a tensor with an empty shape as a scalar - 4 bytes of float32 - so a kernel
    writing n floats overruns its output buffer once n exceeds what the 16-byte arena alignment
    happens to leave spare (n > 4), and the next op reads garbage.

    Every custom op here is elementwise (output shape == input shape), so copy the first input's
    shape onto each unranked output.
    """
    model = flatbuffer_utils.convert_bytearray_to_object(tflite_model)
    for subgraph in model.subgraphs:
        for op in subgraph.operators:
            if not model.operatorCodes[op.opcodeIndex].customCode:
                continue
            src = subgraph.tensors[op.inputs[0]]
            for out_idx in op.outputs:
                out = subgraph.tensors[out_idx]
                if out.hasRank:
                    continue
                if not src.hasRank:
                    raise ValueError(
                        f"Custom op input tensor '{src.name}' is unranked too, so its output "
                        f"'{out.name}' has no shape to inherit.")
                out.shape = src.shape
                out.shapeSignature = src.shapeSignature
                out.hasRank = True
    return bytes(flatbuffer_utils.convert_object_to_bytearray(model))


FUSED_OP_NAME = "LIFEnsembleAccel"
_FUSION_PATTERN = ["FULLY_CONNECTED", "LIFSpikeLayer", "FULLY_CONNECTED", "HardwareSynapseLayer"]


def fuse_lif_ensembles(tflite_model: bytes) -> bytes:
    """
    Replaces every  FULLY_CONNECTED (encoders) -> LIFSpikeLayer -> FULLY_CONNECTED (decoders) -> HardwareSynapseLayer
    chain with ONE custom op, LIFEnsembleAccel, with inputs [x, encoder weights, bias, decoder weights] and the LIF and
    synapse constants merged into its custom_options.

    Why: a Nengo ensemble is one unit, and the LIF accelerator core computes the whole chain (encode, LIF, decode,
    synapse) in a single call per timestep. Four separate ops cannot use it, because the core cannot be handed a
    neuron current or a spike vector in the middle of the chain; the weights it needs are in the two FC ops.

    A chain is fused only if the core can really do it: float32 constant weights, no fused activation, a decoder bias
    that is all zeros, matching input and output dimensions, and intermediate tensors used by nothing else. Any chain
    that does not qualify is left as the four ops. Intermediate tensors of fused chains are removed from the model.
    """
    model = flatbuffer_utils.convert_bytearray_to_object(tflite_model)
    CUSTOM = schema.BuiltinOperator.CUSTOM
    FC = schema.BuiltinOperator.FULLY_CONNECTED

    def kind(op):
        oc = model.operatorCodes[op.opcodeIndex]
        code = max(oc.builtinCode, oc.deprecatedBuiltinCode)
        if code == CUSTOM:
            return (oc.customCode or b"").decode()
        return "FULLY_CONNECTED" if code == FC else "other"

    fused_code_index = None
    n_fused = 0
    for sg in model.subgraphs:
        tensors, buffers = sg.tensors, model.buffers

        def const(t_idx):
            """float32 constant tensor as an array, or None"""
            if t_idx < 0:
                return None
            t = tensors[t_idx]
            b = buffers[t.buffer]
            if t.type != schema.TensorType.FLOAT32 or b.data is None or len(b.data) == 0:
                return None
            return np.frombuffer(bytes(b.data), dtype=np.float32).reshape(tuple(t.shape))

        uses = {}
        for op in sg.operators:
            for t in list(op.inputs) + list(op.outputs):
                uses[t] = uses.get(t, 0) + 1
        for t in list(sg.inputs) + list(sg.outputs):
            uses[t] = uses.get(t, 0) + 5            # a graph input/output is never an internal tensor

        ops, out, i = list(sg.operators), [], 0
        while i < len(ops):
            w = ops[i:i + 4]
            if len(w) == 4 and [kind(o) for o in w] == _FUSION_PATTERN:
                enc, lif, dec, syn = w
                ok = (len(enc.inputs) == 3 and len(dec.inputs) == 3
                      and enc.outputs[0] == lif.inputs[0] and lif.outputs[0] == dec.inputs[0]
                      and dec.outputs[0] == syn.inputs[0]
                      and all(uses.get(t, 0) == 2 for t in (enc.outputs[0], lif.outputs[0], dec.outputs[0]))
                      and all(getattr(o.builtinOptions, "fusedActivationFunction", 0) == 0 for o in (enc, dec)))
                if ok:
                    ew, eb, dw, db = const(enc.inputs[1]), const(enc.inputs[2]), const(dec.inputs[1]), const(dec.inputs[2])
                    x = tensors[enc.inputs[0]]
                    ok = (ew is not None and eb is not None and dw is not None and ew.ndim == 2 and dw.ndim == 2
                          and (db is None or not np.any(db))
                          and len(x.shape) == 2 and x.shape[0] == 1 and ew.shape[1] == x.shape[1]
                          and dw.shape[1] == ew.shape[0] and dw.shape[0] == ew.shape[1])
                if ok:
                    lo = flexbuffers.Loads(bytes(bytearray(lif.customOptions)))
                    so = flexbuffers.Loads(bytes(bytearray(syn.customOptions)))
                    ok = abs(float(lo["dt"]) - float(so["dt"])) <= 1e-9 * abs(float(lo["dt"]))
                if ok:
                    if fused_code_index is None:
                        oc = schema.OperatorCodeT()
                        oc.builtinCode = CUSTOM
                        oc.deprecatedBuiltinCode = CUSTOM
                        oc.customCode = FUSED_OP_NAME.encode()
                        oc.version = 1
                        model.operatorCodes.append(oc)
                        fused_code_index = len(model.operatorCodes) - 1
                    merged = {k: float(lo[k]) for k in ("tau_rc", "tau_ref", "v_threshold", "dt")}
                    merged["tau"] = float(so["tau"])
                    new = schema.OperatorT()
                    new.opcodeIndex = fused_code_index
                    new.inputs = np.array([enc.inputs[0], enc.inputs[1], enc.inputs[2], dec.inputs[1]], dtype=np.int32)
                    new.outputs = np.array(list(syn.outputs), dtype=np.int32)
                    new.builtinOptionsType = 0
                    new.customOptions = np.frombuffer(bytes(flexbuffers.Dumps(merged)), dtype=np.uint8)
                    new.customOptionsFormat = lif.customOptionsFormat
                    out.append(new)
                    n_fused += 1
                    i += 4
                    continue
            out.append(ops[i])
            i += 1
        sg.operators = out

        # drop the tensors nothing refers to any more (J, spikes, decoded, decoder bias) and renumber the rest
        used = set(int(t) for t in list(sg.inputs) + list(sg.outputs))
        for op in sg.operators:
            used.update(int(t) for t in list(op.inputs) + list(op.outputs) if t >= 0)
        remap, kept = {}, []
        for old, t in enumerate(sg.tensors):
            if old in used:
                remap[old] = len(kept)
                kept.append(t)
        if len(kept) != len(sg.tensors):
            sg.tensors = kept
            m = lambda arr: np.array([remap.get(int(t), -1) if t >= 0 else -1 for t in arr], dtype=np.int32)
            sg.inputs, sg.outputs = m(sg.inputs), m(sg.outputs)
            for op in sg.operators:
                op.inputs, op.outputs = m(op.inputs), m(op.outputs)
            for sd in (model.signatureDefs or []):
                for tm in list(sd.inputs or []) + list(sd.outputs or []):
                    tm.tensorIndex = remap.get(int(tm.tensorIndex), tm.tensorIndex)
    if n_fused:
        print("[Fusion] fused %d LIF ensemble(s) into %s ops" % (n_fused, FUSED_OP_NAME))
    return bytes(flatbuffer_utils.convert_object_to_bytearray(model))


def compile_saved_model_to_tflite(saved_model_dir: str, tflite_path: str, fuse_ensembles: bool = False) -> None:
    """
    Invokes the production TFLite compilation subsystem to write out your finalized flatbuffer model binary.
    """
    print("[TFLite Compiler] Compiling saved model to flatbuffer...")
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

    converter.allow_custom_ops = True
    converter.optimizations = []  # Maintain flat structural topologies for hardware register mapping

    tflite_model = _give_custom_op_outputs_a_shape(converter.convert())
    if fuse_ensembles:
        tflite_model = fuse_lif_ensembles(tflite_model)

    os.makedirs(os.path.dirname(tflite_path) or ".", exist_ok=True)
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)


# =====================================================================
# PIPELINE ORCHESTRATOR
# =====================================================================

def convert_and_inject_complex_dag(
        sim: nengo.Simulator,
        network: nengo.Network,
        start_nodes: Union[nengo.Node, List[nengo.Node]],
        output_nodes: Union[NengoGraphObject, List[NengoGraphObject]],
        tflite_path: str = "snn.tflite",
        fuse_ensembles: bool = False
) -> None:
    """
    Executes the comprehensive pipeline to transform your architectural Nengo model
    into a custom-op TFLite deployment bundle. The custom hardware ops (and the solved
    constants they carry) are emitted directly by the Keras layers themselves - see
    layers/custom_ops.py - so there is no post-save patching step.

    fuse_ensembles=True additionally merges each FC -> LIF -> FC -> synapse chain into one LIFEnsembleAccel op,
    the form the LIF accelerator core runs (see fuse_lif_ensembles); the default keeps the four separate ops.
    """
    # Step 1: Model conversion
    sorted_nodes = topological_sort_and_detect_loops(network)
    keras_model = build_keras_model_from_nengo(sim, network, start_nodes, output_nodes, sorted_nodes)
    print("[Pipeline] Keras structural translation complete.")

    # Use secure sandbox memory allocation context for disk-based transformation steps
    temp_dir = tempfile.mkdtemp()
    try:
        # Step 2: Serialize the model to storage disk
        keras_model.save(temp_dir)

        # Step 3: Final flatbuffer generation
        compile_saved_model_to_tflite(temp_dir, tflite_path, fuse_ensembles)
        print(f"[Pipeline] Success! Final compiled binary delivered to -> {tflite_path}")

    finally:
        # Step 4: Clear out temporary scratchpad workspace assets from filesystem
        shutil.rmtree(temp_dir)
