"""Signal conditioning, montage geometry, and rolling buffer utilities."""

from .montage import MNI305_COORDS, PRESET_MONTAGES, get_mni305_positions
from .preprocess import ArtifactReport, check_artifacts, preprocess_eeg_window
from .ring_buffer import EEGRingBuffer

__all__ = [
    "ArtifactReport",
    "EEGRingBuffer",
    "MNI305_COORDS",
    "PRESET_MONTAGES",
    "check_artifacts",
    "get_mni305_positions",
    "preprocess_eeg_window",
]
