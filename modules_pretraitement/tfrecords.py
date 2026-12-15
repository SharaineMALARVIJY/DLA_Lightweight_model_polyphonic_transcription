"""Read and write whole-take TFExamples in the Basic Pitch wire format."""

from pathlib import Path

import tensorflow as tf

from .constants import AUDIO_N_CHANNELS, AUDIO_SAMPLE_RATE, TARGET_WIDTHS
from .targets import sparse_matrix


_SCHEMA = {
    key: tf.io.FixedLenFeature([], tf.string)
    for key in ("file_id", "source", "audio_wav", "notes_onsets_shape", "contours_shape")
}
for _name in TARGET_WIDTHS:
    for _suffix in ("indices", "values"):
        _SCHEMA[f"{_name}s_{_suffix}"] = tf.io.FixedLenFeature([], tf.string)


def serialize_example(track_id, wav_path, targets, *, source):
    """Build a TFExample with PCM WAV bytes and serialized sparse tensors."""
    payload = {
        "file_id": track_id.encode(),
        "source": source.encode(),
        "audio_wav": Path(wav_path).read_bytes(),
    }

    def packed(value, dtype):
        return tf.io.serialize_tensor(tf.convert_to_tensor(value, dtype=dtype)).numpy()

    for name, (indices, values, shape) in targets.items():
        payload[f"{name}s_indices"] = packed(tf.reshape(tf.convert_to_tensor(indices, tf.int64), (-1, 2)), tf.int64)
        payload[f"{name}s_values"] = packed(values, tf.float32)
    payload["notes_onsets_shape"] = packed(targets["note"][2], tf.int64)
    payload["contours_shape"] = packed(targets["contour"][2], tf.int64)
    features = {
        name: tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))
        for name, value in payload.items()
    }
    return tf.train.Example(features=tf.train.Features(feature=features))


def decode_example(record):
    """Return a mono float32 WAV, dense targets and availability weights."""
    fields = tf.io.parse_single_example(record, _SCHEMA)
    audio, rate = tf.audio.decode_wav(fields["audio_wav"], desired_channels=AUDIO_N_CHANNELS)
    tf.debugging.assert_equal(rate, AUDIO_SAMPLE_RATE)
    note_shape = tf.io.parse_tensor(fields["notes_onsets_shape"], tf.int64)
    contour_shape = tf.io.parse_tensor(fields["contours_shape"], tf.int64)
    frames = tf.maximum(note_shape[0], contour_shape[0])
    targets, weights = {}, {}
    for name, width in TARGET_WIDTHS.items():
        shape = contour_shape if name == "contour" else note_shape
        indices = tf.io.parse_tensor(fields[f"{name}s_indices"], tf.int64)
        values = tf.io.parse_tensor(fields[f"{name}s_values"], tf.float32)
        available = shape[0] > 0
        targets[name] = tf.ensure_shape(tf.cond(
            available,
            lambda: sparse_matrix(indices, values, shape),
            lambda: tf.zeros([frames, width], tf.float32),
        ), [None, width])
        weights[name] = tf.cast(available, tf.float32)
    return audio, targets, weights


def find_reference(directory: Path, track_id: str):
    """Locate a reference example by file_id without relying on shard names."""
    for path in sorted(directory.glob("*.tfrecord")):
        for record in tf.data.TFRecordDataset(str(path)).as_numpy_iterator():
            example = tf.train.Example.FromString(record)
            if list(example.features.feature["file_id"].bytes_list.value) == [track_id.encode()]:
                return path, record
    raise FileNotFoundError(f"{track_id} est absent des TFRecords de {directory}")
