"""Basic Pitch audio, annotation and spectral conventions."""

import math
from typing import NamedTuple

import numpy as np

AUDIO_SAMPLE_RATE = 22_050
AUDIO_N_CHANNELS = 1
AUDIO_WINDOW_LENGTH = 2
FFT_HOP = 256
ANNOTATIONS_FPS = AUDIO_SAMPLE_RATE // FFT_HOP
ANNOTATION_HOP = 1 / ANNOTATIONS_FPS

ANNOTATIONS_BASE_FREQUENCY = 27.5
ANNOTATIONS_N_SEMITONES = 88
SEMITONES_PER_OCTAVE = 12
NOTES_BINS_PER_SEMITONE = 1
CONTOURS_BINS_PER_SEMITONE = 3
BINS_PER_OCTAVE = SEMITONES_PER_OCTAVE * CONTOURS_BINS_PER_SEMITONE
N_FREQ_BINS_NOTES = ANNOTATIONS_N_SEMITONES
N_FREQ_BINS_CONTOURS = ANNOTATIONS_N_SEMITONES * CONTOURS_BINS_PER_SEMITONE
FREQ_BINS_NOTES = ANNOTATIONS_BASE_FREQUENCY * (2 ** (1 / SEMITONES_PER_OCTAVE)) ** np.arange(N_FREQ_BINS_NOTES)
FREQ_BINS_CONTOURS = ANNOTATIONS_BASE_FREQUENCY * (2 ** (1 / BINS_PER_OCTAVE)) ** np.arange(N_FREQ_BINS_CONTOURS)
HARMONICS = (0.5, 1, 2, 3, 4, 5, 6, 7)
TARGET_WIDTHS = {"note": N_FREQ_BINS_NOTES, "onset": N_FREQ_BINS_NOTES, "contour": N_FREQ_BINS_CONTOURS}
TARGETS = tuple(TARGET_WIDTHS)


_CQT_SEMITONES = min(
    math.ceil(ANNOTATIONS_N_SEMITONES + SEMITONES_PER_OCTAVE * math.log2(len(HARMONICS))),
    math.floor(SEMITONES_PER_OCTAVE * math.log2(AUDIO_SAMPLE_RATE / (2 * ANNOTATIONS_BASE_FREQUENCY))),
)
CQT_BINS = _CQT_SEMITONES * CONTOURS_BINS_PER_SEMITONE
CQT_OCTAVES = math.ceil(CQT_BINS / BINS_PER_OCTAVE)
MIN_CQT_SAMPLES = 2 ** CQT_OCTAVES


class WindowDimensions(NamedTuple):
    audio_samples: int
    frames: int


def spectral_frame_count(audio_samples: int) -> int:
    """Count the centered frames of a CQT with a 256-sample hop."""
    return audio_samples // FFT_HOP + 1


def window_dimensions(duration: float = AUDIO_WINDOW_LENGTH) -> WindowDimensions:
    """Resolve a nominal duration on the label grid and synchronize the CQT."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("La durée nominale doit être finie et strictement positive.")

    frames = round(duration * ANNOTATIONS_FPS)
    nominal_samples = round(duration * AUDIO_SAMPLE_RATE) - FFT_HOP
    # Keep the closest audio length whose centered CQT has exactly this many frames.
    first_aligned = (frames - 1) * FFT_HOP
    last_aligned = frames * FFT_HOP - 1
    samples = min(max(nominal_samples, first_aligned), last_aligned)
    if samples < MIN_CQT_SAMPLES:
        raise ValueError(f"La fenêtre doit contenir au moins {MIN_CQT_SAMPLES} échantillons pour la CQT.")
    return WindowDimensions(samples, spectral_frame_count(samples))


AUDIO_N_SAMPLES, ANNOT_N_FRAMES = window_dimensions()
