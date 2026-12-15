"""Basic Pitch waveform preparation."""

from pathlib import Path

import sox

from .constants import AUDIO_N_CHANNELS, AUDIO_SAMPLE_RATE


def resample_audio(source: Path, destination: Path) -> None:
    """Convert WAV audio to mono at 22,050 Hz."""
    converter = sox.Transformer()
    converter.rate(AUDIO_SAMPLE_RATE)
    converter.channels(AUDIO_N_CHANNELS)
    converter.build(str(source), str(destination))


def audio_duration(path: Path) -> float:
    """Return duration in seconds using the same rounding as the SoX reference."""
    return sox.file_info.duration(str(path))
