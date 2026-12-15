"""Adapt GuitarSet microphone WAV and JAMS files to the generic preprocessing."""

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import mirdata
from mirdata.annotations import convert_pitch_units
import tensorflow as tf

from ..audio import audio_duration, resample_audio
from ..targets import Annotations, NoteEvents, PitchFrames, build_targets
from ..tfrecords import serialize_example


@dataclass(frozen=True)
class GuitarSetInput:
    audio_path: Path
    annotation_path: Path
    reference_directory: Path | None = None

    @property
    def reference_split(self) -> str:
        return self.reference_directory.name if self.reference_directory is not None else ""


def inventory_guitarset(source: Path, reference_indexes: Path | None = None):
    """Match the source files by ID and optionally annotate their reference split."""
    source = Path(source)
    audio = {path.stem.removesuffix("_mic"): path for path in (source / "audio_mono-mic").glob("*_mic.wav")}
    annotations = {path.stem: path for path in (source / "annotation").glob("*.jams")}
    unpaired = sorted(audio.keys() ^ annotations.keys())
    if not audio or unpaired:
        raise ValueError(f"WAV micro et JAMS incomplets dans {source}. Pistes non appariées : {unpaired[:5]}")

    references = {}
    if reference_indexes is not None:
        indexes = sorted(Path(reference_indexes).glob("*/index.csv"))
        if not indexes:
            raise FileNotFoundError(f"Aucun index.csv sous {reference_indexes}")
        for path in indexes:
            with path.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    track_id = row["track_id"].strip()
                    if track_id not in audio:
                        raise ValueError(f"Piste absente du corpus : {track_id!r} dans {path}")
                    if track_id in references:
                        raise ValueError(f"Piste répétée dans les index : {track_id}")
                    references[track_id] = path.parent

    return {
        track_id: GuitarSetInput(audio[track_id], annotations[track_id], references.get(track_id))
        for track_id in sorted(audio)
    }


def read_annotations(track, annotation_path: Path) -> Annotations:
    """Let mirdata aggregate the six strings, then export timed events in Hz."""
    if Path(track.jams_path).resolve() != annotation_path.resolve():
        raise ValueError(f"Le JAMS de mirdata diffère de l’inventaire : {track.track_id}")
    notes = track.notes_all
    pitches = track.multif0 if any(track.pitch_contours.values()) else None
    return Annotations(
        notes=NoteEvents(
            notes.intervals, convert_pitch_units(notes.pitches, notes.pitch_unit, "hz")
        ) if notes is not None else None,
        pitches=PitchFrames(pitches.times, pitches.frequency_list) if pitches is not None else None,
    )


def partition_tracks(track_ids, train_percent=0.8, validation_percent=0.1, split_seed=None):
    """Shuffle the mirdata index order and apply Spotify's fractional cutoffs."""
    if not (0 <= train_percent and 0 <= validation_percent and train_percent + validation_percent < 1):
        raise ValueError("Les proportions doivent être positives ou nulles et leur somme inférieure à 1.")
    ordered = list(track_ids)
    if len(ordered) != len(set(ordered)):
        raise ValueError("Identifiants répétés dans l’index source.")
    random.Random(split_seed or None).shuffle(ordered)
    train_limit = len(ordered) * train_percent
    validation_limit = len(ordered) * (train_percent + validation_percent)
    partitions = {name: [] for name in ("train", "validation", "test")}
    for index, track_id in enumerate(ordered):
        if index < train_limit:
            partitions["train"].append(track_id)
        elif index < validation_limit:
            partitions["validation"].append(track_id)
        else:
            partitions["test"].append(track_id)
    return partitions


def generate_dataset(
    source="./data_raw/guitarset", destination="./data/guitarset", *,
    train_percent=0.8, validation_percent=0.1, split_seed=None, batch_size=5,
):
    """Build from raw GuitarSet files, then replace the previous split tree."""
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    reference = Path("data_basic_pitch").resolve()
    if (destination.is_relative_to(reference) or source.is_relative_to(destination)
            or destination.is_relative_to(source)):
        raise ValueError("La destination doit être indépendante des sources et des références Spotify.")
    if batch_size < 1:
        raise ValueError("batch_size doit être positif.")
    output = destination / "splits"

    inventory = inventory_guitarset(source)
    dataset = mirdata.initialize("guitarset", data_home=str(source))
    track_ids = dataset.track_ids
    if set(track_ids) != set(inventory):
        raise ValueError("Le corpus brut doit couvrir l’index GuitarSet de mirdata.")
    partitions = partition_tracks(track_ids, train_percent, validation_percent, split_seed)

    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".guitarset-", dir=destination) as directory:
        work = Path(directory)
        staging = work / "splits"
        wav = work / "microphone.wav"
        for split, ids in partitions.items():
            folder = staging / split
            folder.mkdir(parents=True)
            with (folder / "index.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["track_id"])
                writer.writerows((track_id,) for track_id in ids)
            for offset in range(0, len(ids), batch_size):
                with tf.io.TFRecordWriter(str(folder / f"part-{offset // batch_size:04d}.tfrecord")) as writer:
                    for track_id in ids[offset:offset + batch_size]:
                        entry = inventory[track_id]
                        resample_audio(entry.audio_path, wav)
                        targets = build_targets(
                            read_annotations(dataset.track(track_id), entry.annotation_path), audio_duration(wav)
                        )
                        example = serialize_example(track_id, wav, targets, source="guitarset")
                        writer.write(example.SerializeToString())
                        wav.unlink()
        backup = work / "previous"
        try:
            if output.exists() or output.is_symlink():
                output.rename(backup)
            staging.rename(output)
        except BaseException:
            if (backup.exists() or backup.is_symlink()) and not output.exists():
                backup.rename(output)
            raise
    return {split: len(ids) for split, ids in partitions.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="./data_raw/guitarset")
    parser.add_argument("--destination", default="./data/guitarset")
    parser.add_argument("--train-percent", type=float, default=0.8)
    parser.add_argument("--validation-percent", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--batch-size", type=int, default=5, help="Prises par TFRecord")
    print(generate_dataset(**vars(parser.parse_args())))
