"""Streaming TFRecord loaders for the Basic Pitch split layout."""

import csv
from itertools import zip_longest
from pathlib import Path
import random

import tensorflow as tf

from .augmentation import apply_augmentations
from .constants import AUDIO_SAMPLE_RATE, AUDIO_WINDOW_LENGTH, window_dimensions
from .tfrecords import decode_example
from .windowing import extract_window


def read_split_index(datasets_base_path, dataset_name, split):
    """Read Spotify's single-column index for one fixed partition."""
    if split not in ("train", "validation", "test"):
        raise ValueError(f"Partition inconnue : {split}")
    directory = Path(datasets_base_path) / dataset_name / "splits" / split
    with (directory / "index.csv").open(newline="", encoding="utf-8") as stream:
        index = csv.DictReader(stream)
        if index.fieldnames != ["track_id"]:
            raise ValueError(f"Index invalide : {directory}")
        tracks = [row["track_id"] for row in index]
    if any(not track for track in tracks) or len(set(tracks)) != len(tracks):
        raise ValueError(f"Identifiants absents ou répétés : {directory}")
    return tracks


def _split_shards(base, names, split, sample_weights, seed):
    groups = []
    for name in names:
        tracks = read_split_index(base, name, split)
        folder = Path(base) / name / "splits" / split
        files = sorted(str(path) for path in folder.glob("*.tfrecord"))
        if not tracks or not files:
            raise ValueError(f"Partition vide : {folder}")
        groups.append(files)

    def generate():
        if split != "train":
            for paths in zip_longest(*groups):
                yield from (path for path in paths if path is not None)
            return
        rng = random.Random(seed)
        pools = [files.copy() for files, weight in zip(groups, sample_weights) if weight]
        weights = [weight for weight in sample_weights if weight]
        for pool in pools:
            rng.shuffle(pool)
        while all(pools):
            pool, = rng.choices(pools, weights)
            yield pool.pop()

    return tf.data.Dataset.from_generator(generate, output_signature=tf.TensorSpec((), tf.string))


def _windows(files, *, examples_per_take, duration, seed, training, filter_silent,
             num_parallel_reads, num_parallel_calls):
    if examples_per_take < 1:
        raise ValueError("examples_per_take doit être positif.")
    samples, _ = window_dimensions(duration)
    takes = tf.data.TFRecordDataset(files, num_parallel_reads=num_parallel_reads)
    takes = takes.map(decode_example, num_parallel_calls=num_parallel_calls, deterministic=True)
    seeds = tf.data.Dataset.random(seed=seed, rerandomize_each_iteration=training).batch(2, drop_remainder=True)

    def windows(take, draw):
        audio, targets, weights = take
        max_start = tf.maximum(
            tf.cast(tf.shape(audio)[0], tf.float32) / AUDIO_SAMPLE_RATE - samples / AUDIO_SAMPLE_RATE,
            0.0,
        )
        starts = tf.random.stateless_uniform([examples_per_take], draw) * max_start

        def take_window(start):
            clip, labels = extract_window(audio, targets, start, duration=duration)
            return clip, labels, weights

        return tf.data.Dataset.from_tensor_slices(starts).map(take_window)

    def has_labels(_audio, targets, _weights):
        return tf.logical_or(tf.reduce_any(targets["note"] != 0),
                             tf.reduce_any(targets["contour"] != 0))

    # Decode once per take, then extract all its windows incrementally.
    dataset = tf.data.Dataset.zip((takes, seeds)).flat_map(windows)
    return dataset.filter(has_labels) if filter_silent else dataset


def window_dataset(
    files, *, batch_size, examples_per_take, duration=AUDIO_WINDOW_LENGTH,
    shuffle=False, seed=42, filter_silent=False, shuffle_buffer_size=100,
):
    """Yield finite batches in Spotify format from an explicit file selection."""
    files = [str(path) for path in files]
    if not files:
        raise FileNotFoundError("Aucun TFRecord dans la partition demandée.")
    if batch_size < 1:
        raise ValueError("batch_size doit être positif.")
    dataset = _windows(
        tf.data.Dataset.from_tensor_slices(files), examples_per_take=examples_per_take,
        duration=duration, seed=seed, training=shuffle, filter_silent=filter_silent,
        num_parallel_reads=1, num_parallel_calls=1,
    )
    if shuffle:
        dataset = dataset.shuffle(shuffle_buffer_size, seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(1)


def prepare_datasets(
    datasets_base_path, training_shuffle_buffer_size, batch_size, validation_steps,
    datasets_to_use, dataset_sampling_frequency, *, duration=AUDIO_WINDOW_LENGTH,
    augmentation_effects=(), seed=42, train_windows_per_track=20,
    validation_windows_per_track=5, filter_silent=True, num_parallel_reads=1,
    num_parallel_calls=1, prefetch=1,
):
    """Return repeated train and validation streams in Spotify format.

    Validation repeats the same prefix of validation_steps batches without an
    in-memory cache. Training augmentation seeds advance with the data stream.
    """
    names = tuple(datasets_to_use)
    weights = tuple(float(weight) for weight in dataset_sampling_frequency)
    if (not names or len(set(names)) != len(names) or len(names) != len(weights)
            or any(not 0 <= weight <= 1 for weight in weights) or abs(sum(weights) - 1) > 1e-6):
        raise ValueError("Fournir un poids par corpus distinct, avec une somme égale à 1.")
    if batch_size < 1 or validation_steps < 1 or training_shuffle_buffer_size < 0:
        raise ValueError("Vérifier batch_size, validation_steps et la taille du buffer.")
    for name in names:
        train_ids = set(read_split_index(datasets_base_path, name, "train"))
        validation_ids = set(read_split_index(datasets_base_path, name, "validation"))
        if train_ids & validation_ids:
            raise ValueError(f"Des prises de {name} sont communes à train et validation.")

    options = dict(duration=duration, seed=seed, filter_silent=filter_silent,
                   num_parallel_reads=num_parallel_reads, num_parallel_calls=num_parallel_calls)
    train_files = _split_shards(datasets_base_path, names, "train", weights, seed)
    validation_files = _split_shards(datasets_base_path, names, "validation", weights, seed)
    train = _windows(train_files, examples_per_take=train_windows_per_track, training=True, **options)
    if training_shuffle_buffer_size:
        train = train.shuffle(training_shuffle_buffer_size, seed=seed)
    train = train.repeat()
    if augmentation_effects:
        draws = tf.data.Dataset.random(seed=seed + 1, rerandomize_each_iteration=True).batch(2, drop_remainder=True)

        def augment(example, draw):
            audio, targets, weights = example
            return apply_augmentations(audio, augmentation_effects, seed=draw), targets, weights

        train = tf.data.Dataset.zip((train, draws)).map(
            augment, num_parallel_calls=num_parallel_calls, deterministic=True
        )
    validation = _windows(
        validation_files, examples_per_take=validation_windows_per_track, training=False, **options
    ).repeat().batch(batch_size).take(validation_steps).repeat()
    return train.batch(batch_size).prefetch(prefetch), validation.prefetch(prefetch)


def prepare_test_dataset(
    datasets_base_path, batch_size, datasets_to_use, *, duration=AUDIO_WINDOW_LENGTH,
    seed=42, windows_per_track=5, filter_silent=True, num_parallel_reads=1,
    num_parallel_calls=1, prefetch=1,
):
    """Return one finite, deterministic pass over the test partition."""
    names = tuple(datasets_to_use)
    if not names or batch_size < 1:
        raise ValueError("Indiquer au moins un corpus et une taille de lot positive.")
    files = _split_shards(datasets_base_path, names, "test", (), seed)
    test = _windows(
        files, examples_per_take=windows_per_track, duration=duration, seed=seed, training=False,
        filter_silent=filter_silent, num_parallel_reads=num_parallel_reads,
        num_parallel_calls=num_parallel_calls,
    )
    return test.batch(batch_size).prefetch(prefetch)
