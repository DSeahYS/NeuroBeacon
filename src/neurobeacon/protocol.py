"""Wire protocol framing for patient EEG packets and hallway beacon commands."""

from dataclasses import dataclass
from enum import Enum
import struct

import numpy as np
from pydantic import BaseModel

from .config import PACKET_SAMPLES, SAMPLE_RATE_HZ


class BeaconMode(str, Enum):
    """Operational states displayed by the hallway beacon and nurse dashboard."""

    PROTECTED_REST = "PROTECTED_REST"
    AWAKE = "AWAKE"
    CALL_ASSIST = "CALL_ASSIST"
    SIGNAL_LOOSE = "SIGNAL_LOOSE"
    CALIBRATING = "CALIBRATING"


UV_PER_LSB = 0.1
PATIENT_FRAME_MAGIC = b"NB01"
PATIENT_FRAME_STRUCT = struct.Struct("<4sIIHBB40h")


@dataclass(slots=True)
class PatientFrame:
    """Decoded 2-channel EEG packet received from a patient headband or replay source."""

    seq: int
    timestamp_ms: int
    sample_rate_hz: int
    n_samples: int
    flags: int
    samples_uv: np.ndarray


class BeaconCommand(BaseModel):
    """State command emitted to the hallway beacon and dashboard WebSocket stream."""

    mode: BeaconMode
    confidence: float
    p_asleep: float
    p_asleep_raw: float
    p_call: float
    signal_ok: bool
    artifact_reason: str | None = None
    montage: tuple[str, str] = ("Fp1", "Fp2")
    latch_count: int = 0
    calibrated: bool = False
    seq: int = 0
    ts_ms: int = 0


def pack_patient_frame(
    seq: int,
    timestamp_ms: int,
    samples_uv: np.ndarray,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
    flags: int = 0,
) -> bytes:
    """Serialize up to 20 2-channel microvolt samples into a 96-byte NB01 UDP frame."""
    arr = np.asarray(samples_uv, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] < 1:
        raise ValueError(
            f"samples_uv must have shape (2, N) with N >= 1, got {arr.shape}"
        )
    if not (0 <= seq <= 0xFFFFFFFF):
        raise ValueError(f"seq out of uint32 range: {seq}")
    if not (0 <= timestamp_ms <= 0xFFFFFFFF):
        raise ValueError(f"timestamp_ms out of uint32 range: {timestamp_ms}")
    if not (0 <= sample_rate_hz <= 0xFFFF):
        raise ValueError(f"sample_rate_hz out of uint16 range: {sample_rate_hz}")
    if not (0 <= flags <= 0xFF):
        raise ValueError(f"flags out of uint8 range: {flags}")

    n_samples = min(int(arr.shape[1]), PACKET_SAMPLES)
    padded = np.zeros((2, PACKET_SAMPLES), dtype=np.float64)
    padded[:, :n_samples] = arr[:, :n_samples]

    interleaved = padded.T.reshape(-1)
    counts = np.nan_to_num(
        interleaved / UV_PER_LSB, nan=0.0, posinf=32767.0, neginf=-32768.0
    )
    quantized = np.clip(np.rint(counts), -32768, 32767).astype(np.int16)

    return PATIENT_FRAME_STRUCT.pack(
        PATIENT_FRAME_MAGIC,
        seq,
        timestamp_ms,
        sample_rate_hz,
        n_samples,
        flags,
        *quantized.tolist(),
    )


def unpack_patient_frame(data: bytes) -> PatientFrame:
    """Decode and validate a 96-byte NB01 UDP frame into a PatientFrame."""
    if len(data) != PATIENT_FRAME_STRUCT.size:
        raise ValueError(
            f"Expected {PATIENT_FRAME_STRUCT.size} bytes, got {len(data)}"
        )

    magic, seq, timestamp_ms, sample_rate_hz, n_samples, flags, *raw = (
        PATIENT_FRAME_STRUCT.unpack(data)
    )
    if magic != PATIENT_FRAME_MAGIC:
        raise ValueError(f"Invalid frame magic {magic!r}")
    if not (1 <= n_samples <= PACKET_SAMPLES):
        raise ValueError(
            f"n_samples must be in [1, {PACKET_SAMPLES}], got {n_samples}"
        )

    interleaved = np.asarray(raw, dtype=np.float64).reshape(PACKET_SAMPLES, 2)
    samples_uv = (interleaved[:n_samples, :].T * UV_PER_LSB).astype(np.float32)
    return PatientFrame(
        seq=seq,
        timestamp_ms=timestamp_ms,
        sample_rate_hz=sample_rate_hz,
        n_samples=n_samples,
        flags=flags,
        samples_uv=np.ascontiguousarray(samples_uv, dtype=np.float32),
    )
