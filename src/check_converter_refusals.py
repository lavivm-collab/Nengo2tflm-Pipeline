"""
Every construct the converter cannot translate must be refused with a clear message (never converted silently), and
valid networks must pass. Uses validate_network() only, so no Simulator or TFLite conversion is needed.

    PYTHONPATH=".;src" python src/check_converter_refusals.py

The TensorNode cases run only if NengoDL can be imported (set NENGO_DL_PATH to a folder that holds it, if it is not
installed in the environment).
"""
import os
import sys

if os.environ.get("NENGO_DL_PATH"):
    sys.path.insert(0, os.environ["NENGO_DL_PATH"])

import nengo
import tensorflow as tf

from layers.spike_lif import HardwareLIFEnsemble
from layers.synapse import HardwareConnection
from src.converter import validate_network

try:
    import nengo_dl
except ImportError:
    nengo_dl = None


def base():
    """input -> ensemble -> output, everything supported"""
    net = nengo.Network(seed=1)
    with net:
        net.u = nengo.Node([0.1, 0.2], label="In")
        net.e = HardwareLIFEnsemble(8, 2, label="E")
        net.o = nengo.Node(size_in=2, label="Out")
        nengo.Connection(net.u, net.e, synapse=None)
        HardwareConnection(net.e, net.o, synapse=0.01)
    return net


def add(build):
    net = base()
    with net:
        build(net)
    return net


def refused(net, expect):
    try:
        validate_network(net, net.u)
    except NotImplementedError as ex:
        return expect in str(ex), str(ex).splitlines()[1].strip()[:110]
    return False, "accepted"


def second_ensemble(cls=HardwareLIFEnsemble, **kwargs):
    def build(n):
        e2 = cls(6, 2, label="E2", **kwargs)
        HardwareConnection(n.e, e2, synapse=0.01)
    return build


CASES = [
    ("function node", lambda n: nengo.Connection(n.u, nengo.Node(lambda t, x: x * 2, size_in=2, label="F"), synapse=None), "Python function"),
    ("constant node not listed as input", lambda n: nengo.Connection(nengo.Node([1.0, 1.0], label="C"), n.e, synapse=None), "start_nodes"),
    ("plain connection, default synapse", lambda n: nengo.Connection(n.u, nengo.Node(size_in=2, label="P")), "synapse is not converted"),
    ("plain connection with a transform", lambda n: nengo.Connection(n.u, n.e, synapse=None, transform=0.5), "transform is not converted"),
    ("plain connection with a function", lambda n: nengo.Connection(n.u, nengo.Node(size_in=2, label="P"), synapse=None, function=lambda x: x ** 2), "function is not converted"),
    ("plain connection from an ensemble", lambda n: nengo.Connection(n.e, nengo.Node(size_in=2, label="P"), synapse=None), "must be a HardwareConnection"),
    ("slice", lambda n: nengo.Connection(n.u[0], nengo.Node(size_in=1, label="P"), synapse=None), "slices"),
    ("to neurons", lambda n: nengo.Connection(n.u[:1], n.e.neurons, transform=[[1]] * 8, synapse=None), ".neurons"),
    ("Alpha synapse", lambda n: HardwareConnection(n.e, nengo.Node(size_in=2, label="P"), synapse=nengo.Alpha(0.01)), "Lowpass"),
    ("learning rule", lambda n: HardwareConnection(n.e, HardwareLIFEnsemble(6, 2, label="E2"), learning_rule_type=nengo.PES()), "learning rules"),
    ("plain nengo.Ensemble", second_ensemble(cls=nengo.Ensemble), "HardwareLIFEnsemble"),
    ("rectified-linear neurons", second_ensemble(neuron_type=nengo.RectifiedLinear()), "only nengo.LIF"),
    ("adaptive LIF neurons", second_ensemble(neuron_type=nengo.AdaptiveLIF()), "only nengo.LIF"),
    ("LIF with amplitude 0.5", second_ensemble(neuron_type=nengo.LIF(amplitude=0.5)), "amplitude"),
    ("ensemble noise", second_ensemble(noise=nengo.processes.WhiteNoise()), "noise"),
]

if nengo_dl:
    CASES += [
        ("TensorNode with a Python function", lambda n: nengo_dl.Layer(tf.nn.relu)(n.u, shape_in=(2,)), "Keras layer"),
        ("TensorNode with pass_time", lambda n: nengo.Connection(n.u, nengo_dl.TensorNode(lambda t, x: x, shape_in=(2,), shape_out=(2,), pass_time=True), synapse=None), "Keras layer"),
        ("NengoDL neuron layer", lambda n: nengo_dl.Layer(nengo.LIF())(n.u), "not supported"),
    ]

failed = 0
for name, build, expect in CASES:
    ok, message = refused(add(build), expect)
    failed += not ok
    print("%-36s %s  %s" % (name, "refused " if ok else "MISSED  ", message))

valid = [("plain supported network", base())]
if nengo_dl:
    valid.append(("with a Keras TensorNode", add(lambda n: nengo_dl.Layer(tf.keras.layers.Dense(2))(n.u))))
for name, net in valid:
    try:
        validate_network(net, net.u)
        print("%-36s accepted" % name)
    except NotImplementedError as ex:
        failed += 1
        print("%-36s WRONGLY REFUSED %s" % (name, ex))
print("\nREFUSALS: %s (%d problems, %d cases%s)" % ("PASS" if not failed else "FAIL", failed, len(CASES),
                                                    "" if nengo_dl else ", NengoDL cases skipped"))
sys.exit(1 if failed else 0)
