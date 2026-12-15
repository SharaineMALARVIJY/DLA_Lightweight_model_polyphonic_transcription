"""Basic Pitch waveform preparation."""

from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
import sox

from .constants import AUDIO_N_CHANNELS, AUDIO_SAMPLE_RATE


def _resampling_transformer() -> sox.Transformer:
    converter = sox.Transformer()
    converter.rate(AUDIO_SAMPLE_RATE)
    converter.channels(AUDIO_N_CHANNELS)
    return converter


def resample_audio(source: Path, destination: Path) -> None:
    """Convert audio with SoX to mono at 22,050 Hz."""
    _resampling_transformer().build(str(source), str(destination))


def load_audio(source: Path) -> np.ndarray:
    """Load mono float32 audio at 22,050 Hz with shape (samples, 1).

    SoX sends WAV bytes to stdout with the same effects and output encoding
    as resample_audio. SoundFile decodes those bytes and normalizes PCM.
    """
    converter = _resampling_transformer()
    status, wav, error = sox.core.sox(
        [*converter.globals, str(source), "-t", "wav", "-", *converter.effects],
        decode_out_with_utf=False,
    )
    if status != 0:
        raise sox.core.SoxError(f"Conversion audio échouée pour {source} : {error}")
    audio, rate = sf.read(BytesIO(wav), dtype="float32", always_2d=True)
    if rate != AUDIO_SAMPLE_RATE or audio.shape[1] != AUDIO_N_CHANNELS:
        raise ValueError(f"Conversion audio inattendue : {rate} Hz, {audio.shape[1]} canaux.")
    return audio


def audio_duration(path: Path) -> float:
    """Return duration in seconds using the same rounding as the SoX reference."""
    return sox.file_info.duration(str(path))
