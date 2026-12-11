"""Tests for binary patient framing and JSON beacon command protocol."""

import numpy as np
import pytest

from neurobeacon.config import RuntimeConfig
from neurobeacon.protocol import (
    PATIENT_FRAME_STRUCT,
    UV_PER_LSB,
    BeaconCommand,
    BeaconMode,
    pack_patient_frame,
    unpack_patient_frame,
)


def test_patient_frame_roundtrip_full_packet() -> None:
    assert PATIENT_FRAME_STRUCT.size == 96
    samples = np.vstack(
        [
            np.linspace(-100.0, 100.0, 20, dtype=np.float32),
            np.linspace(50.0, -50.0, 20, dtype=np.float32),
        ]
    )
    raw = pack_patient_frame(
        seq=42, timestamp_ms=123456, samples_uv=samples, sample_rate_hz=200, flags=3
    )
    assert len(raw) == 96

    frame = unpack_patient_frame(raw)
    assert frame.seq == 42
    assert frame.timestamp_ms == 123456
    assert frame.sample_rate_hz == 200
    assert frame.n_samples == 20
    assert frame.flags == 3
    assert frame.samples_uv.dtype == np.float32
    assert frame.samples_uv.shape == (2, 20)
    np.testing.assert_allclose(frame.samples_uv, samples, atol=UV_PER_LSB)


def test_patient_frame_pads_short_and_slices_long() -> None:
    short = np.ones((2, 7), dtype=np.float32) * 12.3
    short_frame = unpack_patient_frame(pack_patient_frame(1, 10, short))
    assert short_frame.n_samples == 7
    assert short_frame.samples_uv.shape == (2, 7)
    np.testing.assert_allclose(short_frame.samples_uv, short, atol=UV_PER_LSB)

    long_arr = np.arange(50, dtype=np.float32).reshape(2, 25)
    long_frame = unpack_patient_frame(pack_patient_frame(2, 20, long_arr))
    assert long_frame.n_samples == 20
    assert long_frame.samples_uv.shape == (2, 20)
    np.testing.assert_allclose(long_frame.samples_uv, long_arr[:, :20], atol=UV_PER_LSB)


def test_patient_frame_clips_int16_safely() -> None:
    extreme = np.array(
        [[10000.0, -10000.0, np.inf, -np.inf], [0.0, np.nan, 3276.7, -3276.8]],
        dtype=np.float64,
    )
    frame = unpack_patient_frame(pack_patient_frame(0, 0, extreme))
    assert frame.n_samples == 4
    assert np.all(np.isfinite(frame.samples_uv))
    assert np.isclose(frame.samples_uv[0, 0], 3276.7, atol=0.1)
    assert np.isclose(frame.samples_uv[0, 1], -3276.8, atol=0.1)
    assert np.isclose(frame.samples_uv[0, 2], 3276.7, atol=0.1)
    assert np.isclose(frame.samples_uv[0, 3], -3276.8, atol=0.1)


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"short",
        b"BAD1" + b"\x00" * 92,
        PATIENT_FRAME_STRUCT.pack(b"NB01", 0, 0, 200, 0, 0, *([0] * 40)),
        PATIENT_FRAME_STRUCT.pack(b"NB01", 0, 0, 200, 21, 0, *([0] * 40)),
    ],
)
def test_unpack_rejects_corrupt_frames(bad_bytes: bytes) -> None:
    with pytest.raises(ValueError):
        unpack_patient_frame(bad_bytes)


def test_beacon_command_json_roundtrip() -> None:
    cmd = BeaconCommand(
        mode=BeaconMode.PROTECTED_REST,
        confidence=0.87,
        p_asleep=0.87,
        p_asleep_raw=0.91,
        p_call=0.0,
        signal_ok=True,
        montage=("Fp1", "Fp2"),
        latch_count=0,
        calibrated=True,
        seq=12,
        ts_ms=6000,
    )
    decoded = BeaconCommand.model_validate_json(cmd.model_dump_json())
    assert decoded == cmd


def test_runtime_config_defaults() -> None:
    cfg = RuntimeConfig()
    assert cfg.model_size == "xtiny"
    assert cfg.notch_hz == 50.0
    assert cfg.apply_both_notches is False
    assert cfg.montage == ("Fp1", "Fp2")
    assert cfg.beacon_host == "127.0.0.1"
    assert cfg.beacon_port == 5006

