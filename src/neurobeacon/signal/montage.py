"""MNI305 3D electrode coordinates and preset montages for UBM spatial tagging."""

from functools import lru_cache
from typing import Sequence

import mne
import numpy as np

MNI305_COORDS: dict[str, tuple[float, float, float]] = {
    "Fp1": (-0.02943669818341732, 0.08391707390546799, -0.006989994086325169),
    "Fp2": (0.029872311279177666, 0.08489588648080826, -0.00707999337464571),
    "F3": (-0.0502438023686409, 0.05311116576194763, 0.0421920046210289),
    "F4": (0.05183621495962143, 0.05430476740002632, 0.040814004838466644),
    "O1": (-0.02941339649260044, -0.11244901269674301, 0.008838992565870285),
    "O2": (0.02984260953962803, -0.11215601116418839, 0.008799989707767963),
    "Fpz": (0.00011230612290091813, 0.08824697136878967, -0.001712994882836938),
    "Pz": (0.0003247075655963272, -0.08111503720283508, 0.08261498808860779),
}

PRESET_MONTAGES: dict[str, tuple[str, str]] = {
    "Fp1/Fp2": ("Fp1", "Fp2"),
    "F3/F4": ("F3", "F4"),
    "O1/O2": ("O1", "O2"),
    "Fpz/Pz": ("Fpz", "Pz"),
}


@lru_cache(maxsize=1)
def _mne_1020_lookup() -> dict[str, tuple[float, float, float]]:
    montage_name = (
        "colin27_1020"
        if "colin27_1020" in mne.channels.get_builtin_montages()
        else "standard_1020"
    )
    montage = mne.channels.make_standard_montage(montage_name)
    raw_pos = montage.get_positions()["ch_pos"]
    return {
        label.lower(): (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        for label, xyz in raw_pos.items()
    }


def _lookup_channel(label: str) -> tuple[float, float, float]:
    if label in MNI305_COORDS:
        return MNI305_COORDS[label]
    lower_presets = {k.lower(): v for k, v in MNI305_COORDS.items()}
    key = label.strip().lower()
    if key in lower_presets:
        return lower_presets[key]
    mne_map = _mne_1020_lookup()
    if key in mne_map:
        return mne_map[key]
    raise ValueError(f"Unknown 10-20 channel label: {label!r}")


def get_mni305_positions(channels: Sequence[str]) -> np.ndarray:
    """Return MNI305 electrode coordinates in metres as float32 shape (C, 3)."""
    if len(channels) == 0:
        raise ValueError("channels must not be empty")
    coords = [_lookup_channel(ch) for ch in channels]
    return np.asarray(coords, dtype=np.float32)
