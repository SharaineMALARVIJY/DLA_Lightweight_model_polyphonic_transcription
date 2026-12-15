"""Optional, label-preserving audio effects for the training pipeline."""

import tensorflow as tf

from .constants import AUDIO_SAMPLE_RATE


def _waveform(audio):
    signal = tf.convert_to_tensor(audio)
    if signal.shape.rank not in (1, 2):
        raise ValueError("Format audio attendu : (temps,) ou (temps, canaux).")
    if signal.dtype not in (tf.float32, tf.float64):
        raise TypeError("Le signal doit être en float32 ou float64.")
    tf.debugging.assert_positive(tf.shape(signal)[0], "Le signal doit contenir au moins un échantillon.")
    return signal, signal[:, None] if signal.shape.rank == 1 else signal


def _normal(shape, dtype, seed):
    if seed is None:
        return tf.random.normal(shape, dtype=dtype)
    return tf.random.stateless_normal(shape, seed, dtype=dtype)


def _scalar(value, dtype):
    return tf.cast(tf.convert_to_tensor(value), dtype)


def add_noise(audio, snr_db=30.0, *, seed=None):
    """Add Gaussian noise at the requested per-channel RMS SNR.

    Silence stays silent. Supply a pair of integers for stateless randomness.
    """
    original, signal = _waveform(audio)
    snr_db = _scalar(snr_db, signal.dtype)
    tf.debugging.assert_all_finite(snr_db, "Le SNR doit être fini.")
    noise = _normal(tf.shape(signal), signal.dtype, seed)
    noise -= tf.reduce_mean(noise, axis=0, keepdims=True)
    signal_rms = tf.sqrt(tf.reduce_mean(tf.square(signal), axis=0))
    noise_rms = tf.sqrt(tf.reduce_mean(tf.square(noise), axis=0))
    scale = tf.math.divide_no_nan(signal_rms, noise_rms) * 10 ** (-snr_db / 20)
    return tf.reshape(signal + scale * noise, tf.shape(original))


def equalize(audio, center_hz=1000.0, gain_db=3.0, width_octaves=0.75, *,
             taps=513, sample_rate=AUDIO_SAMPLE_RATE):
    """Apply a centered FIR bell whose gain in dB is Gaussian in log frequency.

    The odd filter length ensures zero bulk delay. The centered convolution
    uses zeros beyond the supplied interval.
    """
    original, signal = _waveform(audio)
    if taps < 3 or taps % 2 == 0:
        raise ValueError("Le filtre requiert un nombre impair de coefficients, au moins trois.")
    dtype = signal.dtype
    center = _scalar(center_hz, dtype)
    gain = _scalar(gain_db, dtype)
    width = _scalar(width_octaves, dtype)
    tf.debugging.assert_positive(center)
    tf.debugging.assert_less(center, _scalar(sample_rate / 2, dtype))
    tf.debugging.assert_positive(width)
    tf.debugging.assert_all_finite(gain, "Le gain doit être fini.")

    fft_size = 1 << (4 * taps - 1).bit_length()
    bin_width = _scalar(sample_rate / fft_size, dtype)
    frequencies = tf.range(fft_size // 2 + 1, dtype=dtype) * bin_width
    log_distance = tf.math.log(tf.maximum(frequencies, bin_width) / center) / tf.math.log(_scalar(2, dtype))
    bell = gain * tf.exp(-0.5 * tf.square(log_distance / width))
    # A bell has zero gain at DC on the logarithmic frequency axis.
    magnitude = tf.concat([tf.ones((1,), dtype), 10 ** (bell[1:] / 20)], axis=0)
    response = tf.signal.irfft(tf.complex(magnitude, tf.zeros_like(magnitude)), [fft_size])
    radius = taps // 2
    kernel = tf.concat([response[-radius:], response[:radius + 1]], axis=0)
    kernel *= tf.signal.hann_window(taps, periodic=False, dtype=dtype)
    filtered = tf.nn.conv1d(tf.transpose(signal)[..., None], kernel[:, None, None], 1, "SAME")
    return tf.reshape(tf.transpose(filtered[..., 0]), tf.shape(original))


def reverberate(audio, decay_seconds=0.35, wet_gain=0.2, *, seed=None,
                impulse_response=None, sample_rate=AUDIO_SAMPLE_RATE):
    """Add a causal wet signal while retaining a unit direct path.

    The synthetic response has a zero first sample followed by exponentially
    decaying noise (60 dB by decay_seconds) with unit L2 norm. An externally
    supplied one-dimensional wet response is used at its original scale.
    """
    original, signal = _waveform(audio)
    dtype = signal.dtype
    wet_gain = _scalar(wet_gain, dtype)
    tf.debugging.assert_non_negative(wet_gain)
    tf.debugging.assert_all_finite(wet_gain, "Le gain de réverbération doit être fini.")
    if impulse_response is None:
        decay = _scalar(decay_seconds, dtype)
        tf.debugging.assert_positive(decay)
        tf.debugging.assert_all_finite(decay, "Le temps de décroissance doit être fini.")
        steps = tf.maximum(tf.cast(tf.round(decay * sample_rate), tf.int32), 1)
        time = tf.cast(tf.range(1, steps + 1), dtype) / sample_rate
        tail = _normal([steps], dtype, seed) * tf.exp(tf.math.log(_scalar(0.001, dtype)) * time / decay)
        tail = tf.math.divide_no_nan(tail, tf.norm(tail))
        response = tf.concat([tf.zeros((1,), dtype), tail], axis=0)
    else:
        response = tf.ensure_shape(_scalar(impulse_response, dtype), [None])
        tf.debugging.assert_positive(tf.size(response))
        tf.debugging.assert_all_finite(response, "La réponse impulsionnelle doit être finie.")

    samples = tf.shape(signal)[0]
    linear_length = samples + tf.shape(response)[0] - 1
    exponent = tf.cast(tf.math.ceil(tf.math.log(tf.cast(linear_length, tf.float64)) /
                                    tf.math.log(tf.constant(2.0, tf.float64))), tf.int32)
    fft_length = [tf.bitwise.left_shift(1, exponent)]
    spectrum = tf.signal.rfft(tf.transpose(signal), fft_length)
    wet = tf.signal.irfft(spectrum * tf.signal.rfft(response, fft_length), fft_length)
    return tf.reshape(signal + wet_gain * tf.transpose(wet[:, :samples]), tf.shape(original))


def apply_augmentations(audio, effects, *, seed=None):
    """Apply (probability, effect) pairs in order; an effect takes (audio, seed)."""
    signal = tf.convert_to_tensor(audio)
    if seed is not None:
        seeds = tf.random.experimental.stateless_split(seed, 2 * len(effects))
    for index, (probability, effect) in enumerate(effects):
        if not 0 <= probability <= 1:
            raise ValueError("Chaque probabilité doit appartenir à [0, 1].")
        if probability == 0:
            continue
        effect_seed = None if seed is None else seeds[2 * index + 1]
        if probability == 1:
            signal = effect(signal, effect_seed)
        else:
            draw = tf.random.uniform(()) if seed is None else tf.random.stateless_uniform((), seeds[2 * index])
            signal = tf.cond(draw < probability, lambda: effect(signal, effect_seed), lambda: signal)
    return signal
