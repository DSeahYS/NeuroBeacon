"""Tests for artifact detection, EEG preprocessing, MNI305 montages, and ring buffer."""

import threading

import numpy as np
import pytest
from scipy import signal

from neurobeacon.signal.montage import (
    MNI305_COORDS,
    PRESET_MONTAGES,
    get_mni305_positions,
)
from neurobeacon.signal.preprocess import check_artifacts, preprocess_eeg_window
from neurobeacon.signal.ring_buffer import EEGRingBuffer


def _make_clean_eeg(
    n_channels: int = 2, n_samples: int = 1600, sfreq: float = 200.0
) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / sfreq
    ch0 = 20.0 * np.sin(2 * np.pi * 10.0 * t) + 5.0 * np.sin(2 * np.pi * 3.0 * t)
    ch1 = 15.0 * np.sin(2 * np.pi * 11.0 * t) + 8.0 * np.sin(2 * np.pi * 2.0 * t)
    base = np.vstack([ch0, ch1])
    if n_channels != 2:
        base = np.tile(ch0, (n_channels, 1))
    return base.astype(np.float32)


def test_check_artifacts_clean_flatline_saturated_and_non_finite() -> None:
    clean = _make_clean_eeg()
    rep_clean = check_artifacts(clean)
    assert rep_clean.ok is True
    assert rep_clean.reason is None
    assert rep_clean.flatline is False
    assert rep_clean.saturated is False

    flat = np.ones((2, 1600), dtype=np.float32) * 10.0
    rep_flat = check_artifacts(flat)
    assert rep_flat.ok is False
    assert rep_flat.flatline is True
    assert rep_flat.saturated is False

    sat = _make_clean_eeg()
    sat[1, 500] = 600.0
    rep_sat = check_artifacts(sat)
    assert rep_sat.ok is False
    assert rep_sat.saturated is True

    with_nan = _make_clean_eeg()
    with_nan[0, 10] = np.nan
    rep_nan = check_artifacts(with_nan)
    assert rep_nan.ok is False
    assert rep_nan.reason == "non_finite"

    with_inf = _make_clean_eeg()
    with_inf[1, 20] = np.inf
    rep_inf = check_artifacts(with_inf)
    assert rep_inf.ok is False
    assert rep_inf.reason == "non_finite"


def test_preprocess_bandpass_notch_and_robust_scaling() -> None:
    sfreq = 200.0
    n_samples = 1600
    t = np.arange(n_samples, dtype=np.float64) / sfreq

    # Include DC offset, 10 Hz physiological wave, 50 Hz mains, and 60 Hz interference.
    sig = (
        150.0
        + 20.0 * np.sin(2 * np.pi * 10.0 * t)
        + 40.0 * np.sin(2 * np.pi * 50.0 * t)
        + 40.0 * np.sin(2 * np.pi * 60.0 * t)
    )
    window = np.vstack([sig, sig])

    out_50 = preprocess_eeg_window(
        window, sfreq=sfreq, notch_hz=50.0, apply_both_notches=False
    )
    assert out_50.shape == (2, n_samples)
    assert out_50.dtype == np.float32
    assert abs(float(np.mean(out_50[0]))) < 0.1
    assert np.max(np.abs(out_50)) <= 20.0

    freqs, psd_50 = signal.welch(out_50[0], fs=sfreq, nperseg=400)
    idx_10 = int(np.argmin(np.abs(freqs - 10.0)))
    idx_50 = int(np.argmin(np.abs(freqs - 50.0)))
    idx_60 = int(np.argmin(np.abs(freqs - 60.0)))
    assert psd_50[idx_50] < psd_50[idx_10] * 0.05
    assert psd_50[idx_60] > psd_50[idx_50] * 10.0

    out_both = preprocess_eeg_window(
        window, sfreq=sfreq, notch_hz=50.0, apply_both_notches=True
    )
    _, psd_both = signal.welch(out_both[0], fs=sfreq, nperseg=400)
    assert psd_both[idx_50] < psd_both[idx_10] * 0.05
    assert psd_both[idx_60] < psd_both[idx_10] * 0.05

    flat_out = preprocess_eeg_window(np.ones((2, 1600), dtype=np.float64) * 42.0)
    assert flat_out.shape == (2, 1600)
    assert flat_out.dtype == np.float32
    assert np.all(np.isfinite(flat_out))


def test_montage_presets_and_dynamic_lookup() -> None:
    assert len(PRESET_MONTAGES) == 4
    for ch_pair in PRESET_MONTAGES.values():
        pos = get_mni305_positions(ch_pair)
        assert pos.shape == (2, 3)
        assert pos.dtype == np.float32
        np.testing.assert_allclose(pos[0], MNI305_COORDS[ch_pair[0]], atol=1e-7)
        np.testing.assert_allclose(pos[1], MNI305_COORDS[ch_pair[1]], atol=1e-7)

    dynamic = get_mni305_positions(["Cz", "Oz"])
    assert dynamic.shape == (2, 3)
    assert dynamic.dtype == np.float32
    assert np.all(np.isfinite(dynamic))

    with pytest.raises(ValueError):
        get_mni305_positions(["NOT_A_CHANNEL", "Fp1"])


def test_ring_buffer_ordering_wraparound_and_packet_tracking() -> None:
    buf = EEGRingBuffer(n_channels=2, capacity=10)
    assert buf.is_ready() is False
    assert buf.get_recent(5).shape == (2, 0)

    c1 = np.vstack([np.arange(0, 6), np.arange(100, 106)])
    buf.append(c1, seq=0)
    assert buf.is_ready() is False
    assert buf.total_samples == 6
    assert buf.packet_count == 1
    assert buf.dropped_packets == 0

    c2 = np.vstack([np.arange(6, 13), np.arange(106, 113)])
    # Skip seq=1 and seq=2 -> 2 dropped packets.
    buf.append(c2, seq=3)
    assert buf.is_ready() is True
    assert buf.total_samples == 13
    assert buf.packet_count == 2
    assert buf.dropped_packets == 2

    win = buf.get_window()
    assert win.shape == (2, 10)
    np.testing.assert_array_equal(win[0], np.arange(3, 13, dtype=np.float32))
    np.testing.assert_array_equal(win[1], np.arange(103, 113, dtype=np.float32))

    recent = buf.get_recent(4)
    np.testing.assert_array_equal(recent[0], np.arange(9, 13, dtype=np.float32))

    buf.reset()
    assert buf.is_ready() is False
    assert buf.total_samples == 0
    assert buf.packet_count == 0
    assert buf.dropped_packets == 0


def test_ring_buffer_thread_safety() -> None:
    buf = EEGRingBuffer(n_channels=2, capacity=100)
    errors: list[Exception] = []

    def writer() -> None:
        try:
            for seq in range(50):
                chunk = np.full((2, 10), float(seq), dtype=np.float32)
                buf.append(chunk, seq=seq)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(50):
                win = buf.get_window()
                assert win.shape == (2, 100)
                rec = buf.get_recent(20)
                assert rec.shape[0] == 2
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert buf.is_ready() is True
    assert buf.total_samples == 500
