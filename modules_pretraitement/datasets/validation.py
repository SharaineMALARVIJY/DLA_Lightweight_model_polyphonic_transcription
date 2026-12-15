"""Audit a GuitarSet split tree and compare whole records by track ID."""

import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf

from ..constants import ANNOTATION_HOP, AUDIO_N_CHANNELS, AUDIO_SAMPLE_RATE, TARGET_WIDTHS
from ..data_loader import read_split_index
from ..tfrecords import decode_example


def _fingerprints(example):
    return {
        name: hashlib.sha256(feature.SerializeToString(deterministic=True)).digest()
        for name, feature in example.features.feature.items()
    }


def _track_id(example):
    return example.features.feature["file_id"].bytes_list.value[0].decode()


def validate_corpus(destination: Path, inventory, reference_root: Path | None = None):
    """Check indexes, record coverage and payloads against optional Spotify shards."""
    destination = Path(destination)
    references = {}
    read_records = tf.compat.v1.io.tf_record_iterator
    splits = ("train", "validation", "test")
    if reference_root is not None:
        for split in splits:
            for path in sorted((Path(reference_root) / split).glob("*.tfrecord")):
                for raw in read_records(str(path)):
                    example = tf.train.Example.FromString(raw)
                    key = _track_id(example)
                    if key in references:
                        raise ValueError(f"Référence dupliquée : {key}")
                    references[key] = (split, _fingerprints(example))

    decode = tf.function(decode_example, input_signature=[tf.TensorSpec([], tf.string)])
    seen = set()
    counts, differences = {}, {}
    samples = compared = identical = same_split = record_bytes = shards = 0
    for split in splits:
        ids = set(read_split_index(destination.parent, destination.name, split))
        if ids & seen:
            raise ValueError(f"Prises communes à plusieurs partitions : {sorted(ids & seen)}")
        found = set()
        for path in sorted((destination / "splits" / split).glob("*.tfrecord")):
            record_bytes += path.stat().st_size
            shards += 1
            for raw in read_records(str(path)):
                example = tf.train.Example.FromString(raw)
                key = _track_id(example)
                if key not in ids or key in found or key not in inventory:
                    raise ValueError(f"Identifiant inattendu ou répété dans {path} : {key}")
                if example.features.feature["source"].bytes_list.value[0] != b"guitarset":
                    raise ValueError(f"Source inattendue pour {key}")
                found.add(key)
                audio, targets, weights = decode(raw)
                signal = audio.numpy()
                if signal.shape[1] != AUDIO_N_CHANNELS or not np.isfinite(signal).all():
                    raise ValueError(f"Audio invalide : {key}")
                duration = len(signal) / AUDIO_SAMPLE_RATE
                # SoX reports a rounded duration when projecting annotations.
                grids = {
                    len(np.arange(0, duration + error + ANNOTATION_HOP, ANNOTATION_HOP))
                    for error in (-5e-6, 5e-6)
                }
                frames = int(targets["note"].shape[0])
                for name, width in TARGET_WIDTHS.items():
                    target = targets[name].numpy()
                    if (frames not in grids or target.shape != (frames, width)
                            or not np.isfinite(target).all() or float(weights[name]) != 1):
                        raise ValueError(f"Cible invalide : {key}/{name}")
                samples += len(signal)
                if key in references:
                    compared += 1
                    ref_split, ref_fields = references[key]
                    same_split += int(ref_split == split)
                    fields = _fingerprints(example)
                    differing = sorted(k for k in fields.keys() | ref_fields.keys() if fields.get(k) != ref_fields.get(k))
                    if differing:
                        differences[key] = differing
                    else:
                        identical += 1
        if found != ids:
            raise ValueError(f"TFRecords manquants dans {split} : {sorted(ids - found)}")
        seen.update(found)
        counts[split] = len(found)
    if seen != set(inventory):
        raise ValueError("Le corpus ne couvre pas exactement l’inventaire brut.")
    return {
        "valid_records": len(seen), "split_counts": counts, "shards": shards,
        "compared_records": compared, "identical_records": identical, "same_split": same_split,
        "differences": differences, "duration_seconds": samples / AUDIO_SAMPLE_RATE,
        "tfrecord_bytes": record_bytes,
    }
