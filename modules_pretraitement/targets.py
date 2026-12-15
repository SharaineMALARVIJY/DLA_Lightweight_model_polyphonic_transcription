"""Project timed note events and pitch observations independently of the corpus."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.interpolate import interp1d
import tensorflow as tf

from .constants import ANNOTATION_HOP, FREQ_BINS_CONTOURS, FREQ_BINS_NOTES, TARGET_WIDTHS


@dataclass(frozen=True)
class NoteEvents:
    """Start/end pairs in seconds and one frequency in Hz per event."""

    intervals_seconds: np.ndarray
    frequencies_hz: np.ndarray


@dataclass(frozen=True)
class PitchFrames:
    """Times in seconds and the simultaneous frequencies in Hz at each time."""

    times_seconds: np.ndarray
    frequencies_hz: Sequence[Sequence[float]]


@dataclass(frozen=True)
class Annotations:
    """None marks unavailable supervision. Empty observations mark silence."""

    notes: NoteEvents | None = None
    pitches: PitchFrames | None = None


def sparse_matrix(indices, values, shape):
    """Decode a sparse target, allowing repeated activations of the same bin."""
    entries = tf.SparseTensor(
        tf.reshape(tf.convert_to_tensor(indices, tf.int64), [-1, 2]),
        tf.convert_to_tensor(values, tf.float32),
        tf.convert_to_tensor(shape, tf.int64),
    )
    return tf.sparse.to_dense(entries, validate_indices=False)


def _closest_bins(values, grid):
    """Nearest bin, with ties to the lower bin and -1 beyond the grid."""
    upper = np.searchsorted(grid, values).clip(0, len(grid) - 1)
    lower = np.maximum(upper - 1, 0)
    nearest = np.where(values - grid[lower] <= grid[upper] - values, lower, upper)
    return np.where((values < grid[0]) | (values > grid[-1]), -1, nearest)


def build_targets(annotations: Annotations, duration: float):
    """Project source-independent note events and pitch frames onto the target grids."""
    if not np.isfinite(duration) or duration < 0:
        raise ValueError("La durée de la prise doit être finie et positive ou nulle.")
    times = np.arange(0, duration + ANNOTATION_HOP, ANNOTATION_HOP)
    indices = {name: [] for name in TARGET_WIDTHS}

    notes = annotations.notes
    if notes is not None:
        frequencies = notes.frequencies_hz
        valid = frequencies > 0
        bins = _closest_bins(np.log(frequencies[valid]), np.log(FREQ_BINS_NOTES))
        starts, ends = _closest_bins(notes.intervals_seconds[valid], times).T
        for start, end, pitch in zip(starts, ends, bins):
            if pitch < 0:
                continue
            if start >= 0:
                indices["onset"].append((start, pitch))
            if start >= 0 or end >= 0:
                last = end if end >= 0 else len(times) - 1
                indices["note"].extend((frame, pitch) for frame in range(max(start, 0), last + 1))

    pitches = annotations.pitches
    if pitches is not None and len(pitches.times_seconds):
        nearest_frame = interp1d(
            pitches.times_seconds, np.arange(len(pitches.times_seconds)), kind="nearest",
            bounds_error=False, fill_value=-1, assume_sorted=True,
        )(times).astype(np.int64)
        for frame, source in enumerate(nearest_frame):
            if source < 0:
                continue
            frequencies = np.asarray(pitches.frequencies_hz[source])
            bins = _closest_bins(np.log(frequencies[frequencies > 0]), np.log(FREQ_BINS_CONTOURS))
            indices["contour"].extend((frame, pitch) for pitch in bins if pitch >= 0)

    available = {"note": notes is not None, "onset": notes is not None, "contour": pitches is not None}
    return {
        name: (
            np.asarray(rows, dtype=np.int64),
            np.ones(len(rows), dtype=np.float32),
            (len(times) if available[name] else 0, TARGET_WIDTHS[name]),
        )
        for name, rows in indices.items()
    }


def dense_targets(sparse_targets):
    """Expand sparse targets for visualisation and numeric comparison."""
    return {
        name: sparse_matrix(indices, values, shape)
        for name, (indices, values, shape) in sparse_targets.items()
    }
