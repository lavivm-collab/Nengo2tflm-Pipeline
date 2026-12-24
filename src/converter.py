import os
import re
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

from layers.loop_state import LoopRead, LoopWrite

# A component of the Nengo DAG we compile: either a population of neurons or an
# input/output port. Used throughout instead of repeating the Union inline, which had
# already drifted inconsistent (some signatures wrote it as Union[Node, Ensemble] instead).
NengoGraphObject = Union[nengo.Ensemble, nengo.Node]


# =====================================================================
# STAGE 1: GRAPH TOPOLOGY & LOOP VALIDATION
# =====================================================================

def is_tensor_node(obj) -> bool:
    """A NengoDL TensorNode (an ordinary TensorFlow layer inside a Nengo network). NengoDL is not imported here."""
    return any(c.__name__ == "TensorNode" and c.__module__.startswith("nengo_dl") for c in type(obj).__mro__)


def _is_identity(transform) -> bool:
    if transform is None or type(transform).__name__ == "NoTransform":
        return True
    init = getattr(transform, "init", None)
    if isinstance(init, nengo.dists.Distribution) or init is None:
        return False
    init = np.asarray(init)
    return bool(np.all(init == 1)) if init.ndim < 2 else (init.shape[0] == init.shape[1] and np.array_equal(init, np.eye(len(init))))


def validate_network(network: nengo.Network, start_nodes) -> None:
    """
    Refuse everything the converter cannot translate. Without this, whatever it does not know is passed straight
    through: the model converts without an error and computes something else than the Nengo network.
    All problems are reported together.
    """
    starts = start_nodes if isinstance(start_nodes, list) else [start_nodes]
    problems: List[str] = []
    fed = {conn.post_obj for conn in network.all_connections}
    feeding = {conn.pre_obj for conn in network.all_connections}

    def describe(obj) -> str:
        return getattr(obj, "label", None) or type(obj).__name__

    for conn in network.all_connections:
        what = f"connection {describe(conn.pre_obj)} -> {describe(conn.post_obj)}"
        if isinstance(conn.pre_obj, nengo.ensemble.Neurons) or isinstance(conn.post_obj, nengo.ensemble.Neurons):
            problems.append(f"{what}: connections to or from .neurons are not supported")
            continue
        if conn.pre is not conn.pre_obj or conn.post is not conn.post_obj:
            problems.append(f"{what}: slices (a[0] -> b) are not supported")
        if conn.learning_rule_type:
            problems.append(f"{what}: learning rules are not supported")
        if conn.synapse is not None and not (isinstance(conn.synapse, nengo.Lowpass) and conn.synapse.tau > 0):
            problems.append(f"{what}: only a Lowpass synapse with tau > 0 (or synapse=None) is supported, not {conn.synapse}")
        if hasattr(conn, "to_keras"):
            if not isinstance(conn.pre_obj, nengo.Ensemble) and conn.function is not None:
                problems.append(f"{what}: a function on a connection that starts at a node is not supported")
        else:
            if isinstance(conn.pre_obj, nengo.Ensemble):
                problems.append(f"{what}: a connection that starts at an ensemble must be a HardwareConnection "
                                f"(a plain Connection would pass the spikes through without decoding them)")
            if conn.synapse is not None:
                problems.append(f"{what}: a plain Connection's synapse is not converted (Nengo adds one by default); "
                                f"use HardwareConnection, or synapse=None")
            if not _is_identity(conn.transform):
                problems.append(f"{what}: a plain Connection's transform is not converted; use HardwareConnection")
            if conn.function is not None:
                problems.append(f"{what}: a plain Connection's function is not converted; use HardwareConnection")

    for node in network.all_nodes:
        name = f"node {node.label or type(node).__name__}"
        if node in starts:
            if node in fed:
                problems.append(f"{name}: a start node cannot also receive a connection")
        elif is_tensor_node(node):
            if node.pass_time or not isinstance(node.tensor_func, tf.keras.layers.Layer):
                problems.append(f"{name}: only a TensorNode holding a Keras layer (without pass_time) is supported")
        elif node.size_in > 0 and node.output is not None:
            problems.append(f"{name}: computes something with a Python function, which cannot be translated")
        elif node.size_in == 0 and node in feeding:
            problems.append(f"{name}: produces its own values; list it in start_nodes")

    for ens in network.all_ensembles:
        name = f"ensemble {ens.label or ens.n_neurons}"
        if not hasattr(ens, "to_keras"):
            problems.append(f"{name}: must be a HardwareLIFEnsemble")
        elif type(ens.neuron_type) is not nengo.LIF:
            problems.append(f"{name}: only nengo.LIF neurons are supported, not {type(ens.neuron_type).__name__}")
        elif ens.neuron_type.amplitude != 1 or ens.neuron_type.min_voltage != 0:
            problems.append(f"{name}: a LIF amplitude other than 1 or min_voltage other than 0 is not converted")
        if ens.noise is not None:
            problems.append(f"{name}: noise is not converted")

    if problems:
        raise NotImplementedError("The converter cannot translate this network:\n  - " + "\n  - ".join(problems))


def find_loop_connections(network: nengo.Network) -> List[nengo.Connection]:
    """
    The connections to cut so that the graph of one timestep has no cycle. Only a connection with a synapse that
    starts at an ensemble can be cut: a synapse delays by one timestep, so keeping its state in a variable
    (layers/loop_state.py) does not change what the network computes. Nengo only accepts cycles that contain a
    synapse. A self-recurrent connection (ensemble to itself) is the shortest such cycle and is handled the same way.

    As few connections as is easy to find are cut, because a connection that stays keeps the ordinary synapse kernel
    and can be fused: connections pointing "backwards" (towards the inputs) are tried first, and one is cut only if it
    still closes a cycle. In  input -> A -> B -> A  that cuts B -> A alone.
    """
    connections = network.all_connections
    successors: Dict[NengoGraphObject, list] = {}
    for conn in connections:
        successors.setdefault(conn.pre, []).append(conn)

    # distance of every object from the network's sources (objects nothing feeds into)
    fed = {conn.post for conn in connections}
    queue = deque(obj for obj in network.all_nodes + network.all_ensembles if obj not in fed)
    depth = {obj: 0 for obj in queue}
    while queue:
        node = queue.popleft()
        for conn in successors.get(node, []):
            if conn.post not in depth:
                depth[conn.post] = depth[node] + 1
                queue.append(conn.post)

    cut: List[nengo.Connection] = []

    def on_a_cycle(candidate) -> bool:
        seen, stack = set(), [candidate.post]
        while stack:
            node = stack.pop()
            if node == candidate.pre:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(c.post for c in successors.get(node, []) if c not in cut)
        return False

    candidates = [c for c in connections if c.synapse is not None and isinstance(c.pre, nengo.Ensemble)]
    candidates.sort(key=lambda c: depth.get(c.post, 0) - depth.get(c.pre, 0))     # most backward first (stable)
    for conn in candidates:
        if on_a_cycle(conn):
            cut.append(conn)
    return cut


def _check_loop_connection(conn: nengo.Connection) -> None:
    """Refuse the loop connections this converter would silently get wrong."""
    if not isinstance(conn.synapse, nengo.Lowpass) or conn.synapse.tau <= 0:
        raise NotImplementedError(f"Loop connection {conn}: only a Lowpass synapse with tau > 0 is supported.")
    if conn.pre is not conn.pre_obj or conn.post is not conn.post_obj:
        raise NotImplementedError(f"Loop connection {conn}: slices (a[0] -> b) are not supported yet.")


def topological_sort_and_detect_loops(network: nengo.Network, cut=()) -> List[NengoGraphObject]:
    """
    Performs a topological sort on Nengo network components using Kahn's Algorithm, ignoring the connections in
    `cut` (their loops are carried over timesteps by variables). Aborts if a cycle is left over.
    """
    all_objects: List[NengoGraphObject] = network.all_ensembles + network.all_nodes
    adj: Dict[NengoGraphObject, List[nengo.Connection]] = {obj: [] for obj in all_objects}
    in_degree: Dict[NengoGraphObject, int] = {obj: 0 for obj in all_objects}
    cut = set(cut)

    # Build adjacency listing and track entry degrees
    for conn in network.all_connections:
        if conn in cut:
            continue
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
            f"\n[FATAL ERROR] A loop that cannot be cut was found in the Nengo network.\n"
            f"A graph can only carry a loop across timesteps, through a connection that has a synapse and starts at "
            f"an ensemble; this cycle has none.\n"
            f"The following components are locked in the cycle: {problematic_nodes}\n"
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


def _layer_name(label) -> str:
    """A Nengo label as a Keras layer name (which may not contain spaces, <>, parentheses ...)."""
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", str(label))


def _apply_tensor_node(node, x, index: int):
    """
    Insert the Keras layer of a NengoDL TensorNode. Nengo signals are flat vectors, so a layer that wants an image
    gets it reshaped to the node's shape_in and its result flattened again. The layer object is reused, so it keeps
    whatever weights NengoDL gave it (including trained ones).
    """
    shape_in = tuple(node.shape_in)
    if len(shape_in) > 1:
        x = tf.keras.layers.Reshape(shape_in, name=f"TensorNode_{index}_shape_in")(x)
    x = node.tensor_func(x)
    if len(x.shape) > 2:
        x = tf.keras.layers.Reshape((node.size_out,), name=f"TensorNode_{index}_flatten")(x)
    if x.shape[-1] != node.size_out:
        raise ValueError(f"TensorNode {node.label}: its layer gives {x.shape[-1]} values, Nengo expects {node.size_out}")
    return x


def build_keras_model_from_nengo(
        sim: nengo.Simulator,
        network: nengo.Network,
        start_nodes: Union[nengo.Node, List[nengo.Node]],
        output_nodes: Union[NengoGraphObject, List[NengoGraphObject]],
        sorted_nodes: List[NengoGraphObject],
        cut: List[nengo.Connection] = ()
) -> tf.keras.Model:
    """
    Parses a validated Nengo DAG and compiles it sequentially into an executable
    TensorFlow Functional Keras Model. `cut` lists the loop connections (see find_loop_connections): each is read
    from a variable where it arrives and written at the end of the graph.
    """
    start_list = start_nodes if isinstance(start_nodes, list) else [start_nodes]
    output_list = output_nodes if isinstance(output_nodes, list) else [output_nodes]

    tensor_map: Dict[NengoGraphObject, tf.Tensor] = {}
    input_tensors: List[tf.Tensor] = []

    # 1. Instantiate Network Entry Ports
    # TF layers (TensorNodes) get a fixed batch of 1, so that reshapes do not turn into SHAPE/PACK operators
    batch = 1 if any(is_tensor_node(n) for n in network.all_nodes) else None
    for node in start_list:
        shape = (int(node.size_out),) if hasattr(node, 'size_out') else (1,)
        clean_name = _layer_name(node.label or f"Input_{id(node)}")
        inp = tf.keras.Input(shape=shape, batch_size=batch, name=f"Input_{clean_name}")
        input_tensors.append(inp)
        tensor_map[node] = inp

    print(f"[Model Builder] Instantiated {len(input_tensors)} network inputs.")

    # Loop memory: one variable per cut connection, read before anything uses it.
    loops = []                                      # (connection, variable, tensor read this timestep)
    for i, conn in enumerate(cut):
        _check_loop_connection(conn)
        state = tf.Variable(np.zeros((1, conn.size_out), np.float32), trainable=False, name=f"loop_state_{i}")
        loops.append((conn, state, LoopRead(state, name=f"Loop_Read_{i}")(input_tensors[0])))
    if loops:
        print(f"[Model Builder] {len(loops)} loop connection(s) cut; their state is held in variables.")

    # 2. Route Signals Sequentially via Topologically Sorted Elements
    for obj in sorted_nodes:
        if obj in start_list:
            continue

        incoming_conns = [c for c in network.all_connections if c.post == obj]
        if not incoming_conns:
            continue

        branch_outputs: List[tf.Tensor] = []
        for conn in incoming_conns:
            cut_read = [old for c, _, old in loops if c is conn]
            if cut_read:                            # a loop connection delivers what was saved last timestep
                branch_outputs.append(cut_read[0])
                continue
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
            total_input = tf.keras.layers.Add(name=f"ResNet_Sum_{_layer_name(obj.label)}_{len(tensor_map)}"
                                              if obj.label is None else f"ResNet_Sum_{_layer_name(obj.label)}")(branch_outputs)
        else:
            total_input = branch_outputs[0]

        # Execute structural translation logic on destination objects.
        # to_keras() returns layers that are already built and weighted.
        if is_tensor_node(obj):
            tensor_map[obj] = _apply_tensor_node(obj, total_input, len(tensor_map))
        elif hasattr(obj, 'to_keras'):
            x = total_input
            for layer in obj.to_keras(sim):
                x = layer(x)
            tensor_map[obj] = x
        else:
            tensor_map[obj] = total_input

    # Close the loops: decode each cut connection from its pre ensemble's spikes and store the filtered value.
    anchored = next((node for node in output_list if node in tensor_map), None)
    for i, (conn, state, old) in enumerate(loops):
        if anchored is None or conn.pre not in tensor_map:
            raise RuntimeError(f"Loop connection {conn}: its source (or every output) is not reachable from the inputs.")
        decoders = tf.keras.layers.Dense(conn.size_out, name=f"Loop_Decoders_{i}")
        decoders.build((None, conn.pre.n_neurons))
        # Nengo's solved weights already include the connection's function and transform
        decoders.set_weights([sim.data[conn].weights.T.astype(np.float32), np.zeros(conn.size_out, np.float32)])
        write = LoopWrite(state, float(conn.synapse.tau), float(sim.dt), name=f"Loop_Write_{i}")
        tensor_map[anchored] = write([decoders(tensor_map[conn.pre]), old, tensor_map[anchored]])

    # 3. Standardize Final Output Terminals for Clean Netron Visualization Diagrams
    final_outputs = []
    for node in output_list:
        if node in tensor_map:
            clean_name = _layer_name(node.label or f"Output_{id(node)}")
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
                if model.subgraphs[sd.subgraphIndex] is not sg:      # a model with loops has an init subgraph too
                    continue
                for tm in list(sd.inputs or []) + list(sd.outputs or []):
                    tm.tensorIndex = remap.get(int(tm.tensorIndex), tm.tensorIndex)
    if n_fused:
        print("[Fusion] fused %d LIF ensemble(s) into %s ops" % (n_fused, FUSED_OP_NAME))
    return bytes(flatbuffer_utils.convert_object_to_bytearray(model))


def _check_loop_ops(tflite_model: bytes, n_loops: int) -> None:
    """
    The model must save every loop value, and only after the saved value was read: refuse a flatbuffer in which the
    TFLite converter pruned a write or moved a read behind it (either would silently change the network).
    """
    model = flatbuffer_utils.convert_bytearray_to_object(bytearray(tflite_model))
    sg = model.subgraphs[0]

    def code(op):
        oc = model.operatorCodes[op.opcodeIndex]
        return max(oc.builtinCode, oc.deprecatedBuiltinCode)

    handles = {int(op.outputs[0]) for op in sg.operators if code(op) == schema.BuiltinOperator.VAR_HANDLE}
    reads = [(i, int(op.inputs[0])) for i, op in enumerate(sg.operators) if code(op) == schema.BuiltinOperator.READ_VARIABLE]
    writes = [(i, int(op.inputs[0])) for i, op in enumerate(sg.operators) if code(op) == schema.BuiltinOperator.ASSIGN_VARIABLE]
    ok = len(handles) == n_loops and sorted(h for _, h in writes) == sorted(handles)
    ok = ok and all(any(h == w and r < i for r, h in reads) for i, w in writes)
    ok = ok and all(r < i for i, w in writes for r, h in reads if h == w)
    if not ok:
        raise RuntimeError("The converted model does not read and then write each of its %d loop variables once "
                           "(handles %s, reads %s, writes %s)." % (n_loops, sorted(handles), reads, writes))


def compile_saved_model_to_tflite(saved_model_dir: str, tflite_path: str, fuse_ensembles: bool = False,
                                  n_loops: int = 0) -> None:
    """
    Invokes the production TFLite compilation subsystem to write out your finalized flatbuffer model binary.
    """
    print("[TFLite Compiler] Compiling saved model to flatbuffer...")
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)

    converter.allow_custom_ops = True
    converter.optimizations = []  # Maintain flat structural topologies for hardware register mapping
    if n_loops:
        converter.experimental_enable_resource_variables = True     # VAR_HANDLE / READ_VARIABLE / ASSIGN_VARIABLE

    tflite_model = _give_custom_op_outputs_a_shape(converter.convert())
    if fuse_ensembles:
        tflite_model = fuse_lif_ensembles(tflite_model)
    if n_loops:
        _check_loop_ops(tflite_model, n_loops)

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
    validate_network(network, start_nodes)
    cut = find_loop_connections(network)
    sorted_nodes = topological_sort_and_detect_loops(network, cut)
    keras_model = build_keras_model_from_nengo(sim, network, start_nodes, output_nodes, sorted_nodes, cut)
    print("[Pipeline] Keras structural translation complete.")

    # Use secure sandbox memory allocation context for disk-based transformation steps
    temp_dir = tempfile.mkdtemp()
    try:
        # Step 2: Serialize the model to storage disk
        keras_model.save(temp_dir)

        # Step 3: Final flatbuffer generation
        compile_saved_model_to_tflite(temp_dir, tflite_path, fuse_ensembles, n_loops=len(cut))
        print(f"[Pipeline] Success! Final compiled binary delivered to -> {tflite_path}")

    finally:
        # Step 4: Clear out temporary scratchpad workspace assets from filesystem
        shutil.rmtree(temp_dir)
