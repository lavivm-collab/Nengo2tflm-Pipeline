"""
The memory of a loop (a recurrent connection) in the converted model.

A TensorFlow Lite graph has no cycles. A Nengo loop always contains a connection with a synapse, and a synapse delays
by one timestep, so the loop can be cut there: the model reads the saved value at the start of a timestep and writes
the new one at the end. The saved value is a TensorFlow resource variable, which becomes the built-in TFLite
operators VAR_HANDLE / READ_VARIABLE / ASSIGN_VARIABLE (TFLM has kernels for all of them; nothing custom is needed).

    LoopRead   start of the graph:  s            (what the connection delivers this timestep)
    LoopWrite  end of the graph:    s <- a*s + b*decoded     (the lowpass synapse, same coefficients as the kernel)
"""
import numpy as np
import tensorflow as tf


class LoopRead(tf.keras.layers.Layer):
    """Returns the saved value of one cut connection. The input tensor only ties the layer into the Keras graph."""

    def __init__(self, state, **kwargs):
        super().__init__(**kwargs)
        self.state = state

    def call(self, anchor):
        return self.state.read_value()


class LoopWrite(tf.keras.layers.Layer):
    """
    inputs = [decoded, old, passthrough]: stores a*old + b*decoded and returns passthrough unchanged.

    The passthrough is how the write stays in the model: an assignment that no output depends on could be pruned, so
    the caller threads a model output through every LoopWrite.
    """

    def __init__(self, state, tau, dt, **kwargs):
        super().__init__(**kwargs)
        self.state = state
        self.b = float(-np.expm1(-dt / tau))       # as snn::MakeSynapseCoeffs: b = 1 - exp(-dt/tau), a = 1 - b
        self.a = 1.0 - self.b

    def call(self, inputs):
        decoded, old, passthrough = inputs
        write = self.state.assign(self.a * old + self.b * decoded)
        with tf.control_dependencies([] if write is None else [write]):
            return tf.identity(passthrough)
