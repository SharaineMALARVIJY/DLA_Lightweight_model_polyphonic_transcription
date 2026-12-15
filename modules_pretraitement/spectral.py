"""Differentiable, fixed-filter CQT and harmonic stacking for audio windows."""

import math

import numpy as np
from scipy.signal import firwin2, windows
import tensorflow as tf

from .constants import (
    ANNOTATIONS_BASE_FREQUENCY, AUDIO_SAMPLE_RATE, BINS_PER_OCTAVE, CQT_BINS,
    CQT_OCTAVES, FFT_HOP, HARMONICS, MIN_CQT_SAMPLES, N_FREQ_BINS_CONTOURS,
    spectral_frame_count,
)

CQT_FREQUENCIES = ANNOTATIONS_BASE_FREQUENCY * 2 ** (np.arange(CQT_BINS) / BINS_PER_OCTAVE)


def _octave_filters():
    """Design Hann-windowed complex filters for the highest octave."""
    quality = 1 / (2 ** (1 / BINS_PER_OCTAVE) - 1)
    first = CQT_FREQUENCIES[-1] / 2 ** (1 - 1 / BINS_PER_OCTAVE)
    top_octave = first * 2 ** (np.arange(BINS_PER_OCTAVE) / BINS_PER_OCTAVE)
    lengths = np.ceil(quality * AUDIO_SAMPLE_RATE / top_octave).astype(int)
    width = 2 ** math.ceil(math.log2(lengths[0]))
    basis = np.zeros((width, 1, BINS_PER_OCTAVE), dtype=np.complex64)
    for channel, (frequency, length) in enumerate(zip(top_octave, lengths)):
        start = (width - length) // 2
        time = np.arange(length) - (length + 1) // 2
        hann = windows.hann(length, sym=False)
        wave = hann * np.exp(2j * np.pi * frequency * time / AUDIO_SAMPLE_RATE) / length
        basis[start : start + length, 0, channel] = wave / np.linalg.norm(wave, ord=1)
    lengths_all = np.ceil(quality * AUDIO_SAMPLE_RATE / CQT_FREQUENCIES)
    return basis, lengths_all


@tf.keras.utils.register_keras_serializable(package="guitarset")
class ConstantQ(tf.keras.layers.Layer):
    """Transform mono audio into a log-normalized CQT, with optional Keras BN."""

    def __init__(self, use_batchnorm=True, **kwargs):
        super().__init__(**kwargs)
        self.use_batchnorm = use_batchnorm
        self.batch_norm = tf.keras.layers.BatchNormalization() if use_batchnorm else None
        self.input_spec = tf.keras.layers.InputSpec(ndim=3, axes={-1: 1})

    def build(self, input_shape):
        basis, lengths = _octave_filters()
        self.real = tf.constant(basis.real)
        self.imag = tf.constant(basis.imag)
        self.lengths = tf.constant(lengths, tf.float32)
        self.half_width = basis.shape[0] // 2
        transition = 1.001
        cutoff = [0, 0.5 / transition, 0.5 * transition, 1]
        lowpass = firwin2(256, cutoff, [1, 1, 0, 0])
        self.lowpass = tf.constant(lowpass[:, None, None], tf.float32)
        super().build(input_shape)

    def magnitude(self, audio):
        """Calculate the raw magnitudes after the layer has been built."""
        octave_audio = tf.cast(audio, tf.float32)
        tf.debugging.assert_greater_equal(
            tf.shape(octave_audio)[1], MIN_CQT_SAMPLES, "Fenêtre audio trop courte pour la CQT."
        )
        octaves = []
        # The fixed 256-sample hop and nine octaves require no early decimation.
        for octave in range(CQT_OCTAVES):
            if octave:
                octave_audio = tf.nn.conv1d(
                    tf.pad(octave_audio, [[0, 0], [127, 127], [0, 0]]),
                    self.lowpass, stride=2, padding="VALID",
                )
            span = self.half_width
            # Repeated reflection also covers short octaves where tf.pad REFLECT
            # would reject a padding width greater than the signal length.
            length = tf.shape(octave_audio)[1]
            edge = length - 1
            phases = tf.math.floormod(tf.range(-span, length + span), 2 * edge)
            padded = tf.gather(octave_audio, edge - tf.abs(edge - phases), axis=1)
            hop = FFT_HOP >> octave
            real = tf.nn.conv1d(padded, self.real, stride=hop, padding="VALID")
            imag = tf.nn.conv1d(padded, self.imag, stride=hop, padding="VALID")
            octaves.append(tf.stack((real, imag), axis=-1))

        spectrum = tf.concat(octaves[::-1], axis=2)[:, :, -CQT_BINS:, :]
        spectrum *= tf.sqrt(self.lengths)[None, None, :, None]
        energy = tf.reduce_sum(tf.square(spectrum), axis=-1)
        # Keep the magnitude exact and its derivative finite at zero.
        active = energy > 0
        magnitude = tf.where(active, tf.sqrt(tf.where(active, energy, 1.0)), 0.0)
        if audio.shape[1] is not None:
            magnitude.set_shape((audio.shape[0], spectral_frame_count(audio.shape[1]), CQT_BINS))
        return magnitude

    def call(self, audio, training=None):
        magnitude = self.magnitude(audio)
        log_power = 10 * (tf.math.log(tf.square(magnitude) + 1e-10) / tf.math.log(10.0))
        shifted = log_power - tf.reduce_min(log_power, axis=(1, 2), keepdims=True)
        normalized = tf.math.divide_no_nan(
            shifted, tf.reduce_max(shifted, axis=(1, 2), keepdims=True)
        )[..., None]
        return self.batch_norm(normalized, training=training) if self.batch_norm is not None else normalized

    def get_config(self):
        return {**super().get_config(), "use_batchnorm": self.use_batchnorm}


@tf.keras.utils.register_keras_serializable(package="guitarset")
class HarmonicStack(tf.keras.layers.Layer):
    """Align the frequency bins at the eight harmonic ratios."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.input_spec = tf.keras.layers.InputSpec(ndim=4, axes={-1: 1})
        self.shifts = [round(BINS_PER_OCTAVE * math.log2(h)) for h in HARMONICS]

    def call(self, cqt):
        bins = tf.shape(cqt)[2]
        indices = tf.range(N_FREQ_BINS_CONTOURS)[:, None] + tf.constant(self.shifts)
        valid = (indices >= 0) & (indices < bins)
        channels = tf.gather(cqt[..., 0], tf.clip_by_value(indices, 0, bins - 1), axis=2)
        return tf.where(valid[None, None, :, :], channels, 0)


def spectral_features(audio, use_batchnorm=True):
    """Attach the CQT and harmonic stack to a Keras audio input."""
    return HarmonicStack()(ConstantQ(use_batchnorm=use_batchnorm)(audio))
