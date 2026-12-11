"""EEG artifact gating and UBM-matched preprocessing."""

import numpy as np
from pydantic import BaseModel
from scipy import signal


class ArtifactReport(BaseModel):
    """Per-window electrode quality check result."""

    ok: bool
    reason: str | None = None
    p2p_uv: list[float]
    std_uv: list[float]
    flatline: bool
    saturated: bool


def _finite_channel_stats(arr: np.ndarray) -> tuple[list[float], list[float]]:
    p2p_list: list[float] = []
    std_list: list[float] = []
    for ch in arr:
        finite = ch[np.isfinite(ch)]
        if finite.size == 0:
            p2p_list.append(0.0)
            std_list.append(0.0)
        else:
            p2p_list.append(float(np.ptp(finite)))
            std_list.append(float(np.std(finite)))
    return p2p_list, std_list


def check_artifacts(
    window_uv: np.ndarray,
    min_std_uv: float = 0.5,
    max_p2p_uv: float = 500.0,
) -> ArtifactReport:
    """Validate that a (C, N) microvolt window is finite, non-flatline, and unsaturated."""
    arr = np.asarray(window_uv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(
            f"window_uv must have shape (C, N) with C >= 1, N >= 2, got {arr.shape}"
        )

    if not np.all(np.isfinite(arr)):
        p2p_list, std_list = _finite_channel_stats(arr)
        return ArtifactReport(
            ok=False,
            reason="non_finite",
            p2p_uv=p2p_list,
            std_uv=std_list,
            flatline=False,
            saturated=False,
        )

    p2p_per_ch = np.ptp(arr, axis=1)
    std_per_ch = np.std(arr, axis=1)
    flatline = bool(np.any(std_per_ch < min_std_uv))
    saturated = bool(np.any(p2p_per_ch > max_p2p_uv))

    if flatline and saturated:
        reason = "flatline_and_saturated"
    elif flatline:
        reason = "flatline"
    elif saturated:
        reason = "saturated"
    else:
        reason = None

    return ArtifactReport(
        ok=not (flatline or saturated),
        reason=reason,
        p2p_uv=[float(v) for v in p2p_per_ch],
        std_uv=[float(v) for v in std_per_ch],
        flatline=flatline,
        saturated=saturated,
    )


def preprocess_eeg_window(
    window_uv: np.ndarray,
    sfreq: float = 200.0,
    notch_hz: float = 50.0,
    apply_both_notches: bool = False,
) -> np.ndarray:
    """Demean, bandpass (0.1-75 Hz), notch filter, and robustly scale a (C, N) EEG window."""
    x = np.asarray(window_uv, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] <= 30:
        raise ValueError(
            f"window_uv must have shape (C, N) with C >= 1, N > 30, got {x.shape}"
        )
    if sfreq <= 0.0:
        raise ValueError(f"sfreq must be positive, got {sfreq}")

    x = x - np.mean(x, axis=1, keepdims=True)

    nyq = 0.5 * sfreq
    high_hz = min(75.0, nyq * 0.99)
    sos = signal.butter(4, [0.1, high_hz], btype="bandpass", fs=sfreq, output="sos")
    x = signal.sosfiltfilt(sos, x, axis=1)

    notch_freqs = [float(notch_hz)]
    if apply_both_notches:
        for candidate in (50.0, 60.0):
            if abs(candidate - notch_hz) > 1e-3:
                notch_freqs.append(candidate)

    for freq in notch_freqs:
        if 0.0 < freq < nyq:
            b, a = signal.iirnotch(freq, Q=30.0, fs=sfreq)
            x = signal.filtfilt(b, a, x, axis=1)

    q25, q50, q75 = np.percentile(x, [25.0, 50.0, 75.0], axis=1, keepdims=True)
    iqr = np.maximum(q75 - q25, 1e-6)
    scaled = np.clip((x - q50) / iqr, -20.0, 20.0)
    return scaled.astype(np.float32)
