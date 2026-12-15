"""Synchronized audio/target windows without a sampling policy."""

import tensorflow as tf

from .constants import ANNOTATIONS_FPS, AUDIO_SAMPLE_RATE, AUDIO_WINDOW_LENGTH, TARGET_WIDTHS, window_dimensions


def _crop(signal, start, rate, size):
    first = tf.cast(tf.math.round(start * rate), tf.int32)
    length = tf.shape(signal)[0]
    begin = tf.clip_by_value(first, 0, length)
    end = tf.clip_by_value(first + size, begin, length)
    before = tf.clip_by_value(-first, 0, size)
    after = size - before - (end - begin)
    return tf.ensure_shape(tf.pad(signal[begin:end], [[before, after], [0, 0]]),
                           [size, signal.shape[-1]])


def extract_audio_window(audio, start, duration=AUDIO_WINDOW_LENGTH):
    """Extract audio at an explicit start time in seconds, padding with zeros."""
    samples, _ = window_dimensions(duration)
    start = tf.cast(start, tf.float32)
    tf.debugging.assert_all_finite(start, "Instant de départ invalide")
    return _crop(tf.convert_to_tensor(audio), start, AUDIO_SAMPLE_RATE, samples)


def extract_window(audio, targets, start, duration=AUDIO_WINDOW_LENGTH):
    """Apply one origin to both grids and zero-pad any part outside the take."""
    _, frames = window_dimensions(duration)
    start = tf.cast(start, tf.float32)
    return extract_audio_window(audio, start, duration), {
        name: _crop(targets[name], start, ANNOTATIONS_FPS, frames)
        for name in TARGET_WIDTHS
    }


def format_for_keras(targets, weights):
    """Add the target channel and two trailing broadcast axes to each weight."""
    return (
        {name: target[..., None] for name, target in targets.items()},
        {name: tf.convert_to_tensor(weight)[..., None, None] for name, weight in weights.items()},
    )
