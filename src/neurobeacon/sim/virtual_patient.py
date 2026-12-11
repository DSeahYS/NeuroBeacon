"""Synthetic 2-channel EEG generator, Sleep-EDF replay stream, and UDP patient node."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import socket
import time

import numpy as np
from scipy import signal

from ..config import PACKET_SAMPLES, SAMPLE_RATE_HZ, UDP_INGEST_PORT, WINDOW_SAMPLES
from ..protocol import UV_PER_LSB, pack_patient_frame

VALID_INTENTS: tuple[str, ...] = ("calm", "effort")
VALID_FAULTS: tuple[str | None, ...] = (
    None,
    "lead_off_flatline",
    "lead_off_rail",
    "jaw_clench",
    "blink_burst",
)

STAGE_NAMES: dict[int, str] = {
    0: "Wake",
    1: "N1",
    2: "N2",
    3: "N3",
    4: "REM",
}

EPOCH_DURATION_SEC = 30.0
WINDOW_OFFSET_SEC = 11.0

# Paul Kellet / 3-pole Voss pinking IIR filter normalized near 200 Hz.
_PINK_B = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786], dtype=np.float64)
_PINK_A = np.array([1.0, -2.494956002, 2.017265875, -0.522189400], dtype=np.float64)


class SyntheticEEGGenerator:
    """Phase-continuous 2-channel forehead EEG generator with intent and fault modes."""

    def __init__(
        self,
        sfreq: float = float(SAMPLE_RATE_HZ),
        seed: int = 42,
        intent: str = "calm",
        fault: str | None = None,
    ) -> None:
        if sfreq <= 0.0:
            raise ValueError(f"sfreq must be positive, got {sfreq}")
        self.sfreq = float(sfreq)
        self._rng = np.random.default_rng(seed)
        self._sample_idx = 0
        self._pink_zi = np.zeros((2, max(len(_PINK_A), len(_PINK_B)) - 1), dtype=np.float64)
        self._intent = "calm"
        self._fault: str | None = None
        self.set_state(intent=intent, fault=fault)

    @property
    def intent(self) -> str:
        return self._intent

    @intent.setter
    def intent(self, value: str) -> None:
        if value not in VALID_INTENTS:
            raise ValueError(f"intent must be one of {VALID_INTENTS}, got {value!r}")
        self._intent = value

    @property
    def fault(self) -> str | None:
        return self._fault

    @fault.setter
    def fault(self, value: str | None) -> None:
        if value not in VALID_FAULTS:
            raise ValueError(f"fault must be one of {VALID_FAULTS}, got {value!r}")
        self._fault = value

    def set_state(self, intent: str | None = None, fault: str | None = ...) -> None:  # type: ignore[assignment]
        """Update active intent and/or fault injection mode with validation."""
        if intent is not None:
            self.intent = intent
        if fault is not ...:
            self.fault = fault

    def _next_pink_noise(self, n_samples: int) -> np.ndarray:
        white = self._rng.normal(0.0, 1.0, size=(n_samples, 2)).T
        pink = np.empty_like(white)
        for ch in range(2):
            pink[ch], self._pink_zi[ch] = signal.lfilter(
                _PINK_B, _PINK_A, white[ch], zi=self._pink_zi[ch]
            )
        return pink

    def _generate_clean_signal(self, t: np.ndarray, pink: np.ndarray) -> np.ndarray:
        if self._intent == "calm":
            ch0 = (
                15.0 * np.sin(2.0 * np.pi * 10.0 * t)
                + 3.0 * np.sin(2.0 * np.pi * 2.0 * t)
                + 2.0 * np.sin(2.0 * np.pi * 5.0 * t)
                + 4.0 * pink[0]
            )
            ch1 = (
                14.0 * np.sin(2.0 * np.pi * 10.2 * t + 0.08)
                + 3.0 * np.sin(2.0 * np.pi * 2.1 * t)
                + 2.0 * np.sin(2.0 * np.pi * 5.0 * t)
                + 4.0 * pink[1]
            )
            return np.vstack([ch0, ch1])

        ch0 = (
            2.0 * np.sin(2.0 * np.pi * 10.0 * t)
            + 22.0 * np.sin(2.0 * np.pi * 6.0 * t)
            + 10.0 * np.sin(2.0 * np.pi * 19.0 * t)
            + 9.0 * np.sin(2.0 * np.pi * 25.0 * t)
            + 4.0 * pink[0]
        )
        ch1 = (
            2.0 * np.sin(2.0 * np.pi * 10.0 * t + 0.60)
            + 22.0 * np.sin(2.0 * np.pi * 6.0 * t + 0.65)
            + 10.0 * np.sin(2.0 * np.pi * 19.0 * t + 0.55)
            + 9.0 * np.sin(2.0 * np.pi * 25.0 * t + 0.70)
            + 4.0 * pink[1]
        )
        return np.vstack([ch0, ch1])

    def _apply_fault(self, t: np.ndarray, clean: np.ndarray) -> np.ndarray:
        n_samples = t.shape[0]
        if self._fault is None:
            return clean
        if self._fault == "lead_off_flatline":
            return self._rng.normal(0.0, 0.02, size=(2, n_samples))
        if self._fault == "lead_off_rail":
            ch0 = 400.0 * np.sin(2.0 * np.pi * 50.0 * t) + self._rng.normal(0.0, 4.0, n_samples)
            ch1 = 405.0 * np.sin(2.0 * np.pi * 50.0 * t + 0.15) + self._rng.normal(0.0, 4.0, n_samples)
            return np.vstack([ch0, ch1])
        if self._fault == "jaw_clench":
            envelope = 0.65 + 0.35 * np.sin(2.0 * np.pi * 1.5 * t)
            burst_0 = envelope * (
                180.0 * np.sin(2.0 * np.pi * 43.0 * t)
                + 150.0 * np.sin(2.0 * np.pi * 67.0 * t)
                + self._rng.normal(0.0, 95.0, n_samples)
            )
            burst_1 = envelope * (
                175.0 * np.sin(2.0 * np.pi * 47.0 * t + 0.4)
                + 145.0 * np.sin(2.0 * np.pi * 71.0 * t + 0.2)
                + self._rng.normal(0.0, 95.0, n_samples)
            )
            return clean + np.vstack([burst_0, burst_1])
        if self._fault == "blink_burst":
            phase_mod = np.mod(t, 2.5) - 1.25
            blink = 285.0 * np.exp(-0.5 * (phase_mod / 0.075) ** 2)
            # Soft-clip blink peak so transient forehead pulses stay inside 250-380 uV p2p.
            out = clean.copy()
            out[0] += blink
            out[1] += 0.94 * blink
            return np.clip(out, -120.0, 320.0)
        raise ValueError(f"Unsupported fault mode: {self._fault!r}")

    def next_chunk(self, n_samples: int = PACKET_SAMPLES) -> np.ndarray:
        """Generate the next phase-continuous `(2, n_samples)` EEG chunk in microvolts."""
        if n_samples < 1:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        t = (self._sample_idx + np.arange(n_samples, dtype=np.float64)) / self.sfreq
        self._sample_idx += n_samples
        pink = self._next_pink_noise(n_samples)
        clean = self._generate_clean_signal(t, pink)
        out = self._apply_fault(t, clean)
        return np.ascontiguousarray(out, dtype=np.float32)

    def generate_window(self, n_samples: int = WINDOW_SAMPLES) -> np.ndarray:
        """Generate a continuous `(2, n_samples)` window in microvolts."""
        return self.next_chunk(n_samples=n_samples)


def _build_synthetic_overnight(seed: int = 101) -> tuple[np.ndarray, float, np.ndarray, str]:
    rng = np.random.default_rng(seed)
    sfreq = float(SAMPLE_RATE_HZ)
    samples_per_epoch = int(round(EPOCH_DURATION_SEC * sfreq))

    stage_plan = (
        [0] * 8
        + [1] * 4
        + [2] * 10
        + [3] * 10
        + [2] * 4
        + [4] * 8
        + [0] * 4
    )
    epoch_labels = np.asarray(stage_plan, dtype=np.int8)
    total_samples = len(epoch_labels) * samples_per_epoch
    t = np.arange(total_samples, dtype=np.float64) / sfreq
    white = rng.normal(0.0, 1.0, size=(2, total_samples))
    pink = np.vstack(
        [signal.lfilter(_PINK_B, _PINK_A, white[0]), signal.lfilter(_PINK_B, _PINK_A, white[1])]
    )

    data_uv = np.zeros((2, total_samples), dtype=np.float64)
    for ep_idx, stage in enumerate(stage_plan):
        s0 = ep_idx * samples_per_epoch
        s1 = s0 + samples_per_epoch
        te = t[s0:s1]
        pe = pink[:, s0:s1]
        if stage == 0:
            w0 = 16.0 * np.sin(2.0 * np.pi * 10.0 * te) + 4.0 * np.sin(2.0 * np.pi * 20.0 * te)
            w1 = 15.0 * np.sin(2.0 * np.pi * 10.1 * te + 0.1) + 4.0 * np.sin(2.0 * np.pi * 20.0 * te)
            data_uv[:, s0:s1] = np.vstack([w0, w1]) + 3.5 * pe
        elif stage == 1:
            w0 = 18.0 * np.sin(2.0 * np.pi * 5.2 * te) + 10.0 * np.sin(2.0 * np.pi * 2.2 * te)
            w1 = 17.0 * np.sin(2.0 * np.pi * 5.4 * te + 0.2) + 9.0 * np.sin(2.0 * np.pi * 2.1 * te)
            data_uv[:, s0:s1] = np.vstack([w0, w1]) + 4.0 * pe
        elif stage == 2:
            spindle_env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.4 * te)
            w0 = (
                22.0 * np.sin(2.0 * np.pi * 1.8 * te)
                + 14.0 * spindle_env * np.sin(2.0 * np.pi * 13.5 * te)
                + 8.0 * np.sin(2.0 * np.pi * 5.0 * te)
            )
            w1 = (
                20.0 * np.sin(2.0 * np.pi * 1.9 * te + 0.2)
                + 13.0 * spindle_env * np.sin(2.0 * np.pi * 13.5 * te + 0.3)
                + 8.0 * np.sin(2.0 * np.pi * 5.0 * te)
            )
            data_uv[:, s0:s1] = np.vstack([w0, w1]) + 4.5 * pe
        elif stage == 3:
            w0 = 42.0 * np.sin(2.0 * np.pi * 1.1 * te) + 18.0 * np.sin(2.0 * np.pi * 2.0 * te)
            w1 = 40.0 * np.sin(2.0 * np.pi * 1.15 * te + 0.15) + 17.0 * np.sin(2.0 * np.pi * 2.0 * te)
            data_uv[:, s0:s1] = np.vstack([w0, w1]) + 4.0 * pe
        else:
            w0 = 15.0 * np.sin(2.0 * np.pi * 6.0 * te) + 6.0 * np.sin(2.0 * np.pi * 18.0 * te) + 12.0 * np.sin(2.0 * np.pi * 1.5 * te)
            w1 = 14.0 * np.sin(2.0 * np.pi * 6.2 * te + 0.35) + 6.0 * np.sin(2.0 * np.pi * 18.0 * te) + 11.0 * np.sin(2.0 * np.pi * 1.5 * te)
            data_uv[:, s0:s1] = np.vstack([w0, w1]) + 3.5 * pe

    eeg_int16 = np.clip(np.rint(data_uv / UV_PER_LSB), -32768, 32767).astype(np.int16)
    return eeg_int16, sfreq, epoch_labels, "SYNTH-OVERNIGHT"


class SleepReplayStream:
    """Overnight Sleep-EDF replay source supporting 60x epoch stepping and 1x UDP chunks."""

    def __init__(
        self,
        npz_path: str | Path = Path("models/overnight_replay_subject.npz"),
        seed: int = 101,
    ) -> None:
        self.npz_path = Path(npz_path)
        if self.npz_path.is_file():
            with np.load(self.npz_path, allow_pickle=False) as archive:
                self._eeg_int16 = np.asarray(archive["eeg_int16"], dtype=np.int16)
                self.sfreq = float(np.asarray(archive["sfreq"]).item())
                self._epoch_labels = np.asarray(archive["epoch_labels"], dtype=np.int8)
                self.subject_id = str(np.asarray(archive["subject_id"]).item())
            self.is_synthetic = False
        else:
            eeg_int16, sfreq, epoch_labels, subject_id = _build_synthetic_overnight(seed=seed)
            self._eeg_int16 = eeg_int16
            self.sfreq = sfreq
            self._epoch_labels = epoch_labels
            self.subject_id = subject_id
            self.is_synthetic = True

        self._samples_per_epoch = max(WINDOW_SAMPLES, int(round(EPOCH_DURATION_SEC * self.sfreq)))
        max_epochs = max(1, self._eeg_int16.shape[1] // self._samples_per_epoch)
        self.n_epochs = min(len(self._epoch_labels), max_epochs)
        self.total_night_sec = float(self.n_epochs * EPOCH_DURATION_SEC)
        self._epoch_cursor = 0
        self._last_epoch_index = 0
        self._sample_cursor = 0

    @property
    def epoch_index(self) -> int:
        return self._last_epoch_index

    def reset(self) -> None:
        """Reset 60x epoch and 1x sample cursors to the beginning of the recording."""
        self._epoch_cursor = 0
        self._last_epoch_index = 0
        self._sample_cursor = 0

    def next_window_60x(self) -> tuple[np.ndarray, float, float, str | None]:
        """Advance one 30s sleep epoch and return `(window_uv, elapsed_sec, total_sec, stage)`."""
        ep_idx = self._epoch_cursor
        self._last_epoch_index = ep_idx
        self._epoch_cursor = (ep_idx + 1) % self.n_epochs

        offset = min(
            int(round(WINDOW_OFFSET_SEC * self.sfreq)),
            max(0, self._samples_per_epoch - WINDOW_SAMPLES),
        )
        start = ep_idx * self._samples_per_epoch + offset
        stop = start + WINDOW_SAMPLES
        if stop > self._eeg_int16.shape[1]:
            start = max(0, self._eeg_int16.shape[1] - WINDOW_SAMPLES)
            stop = start + WINDOW_SAMPLES

        window_uv = (self._eeg_int16[:, start:stop].astype(np.float32) * UV_PER_LSB)
        elapsed_sec = float((ep_idx + 1) * EPOCH_DURATION_SEC)
        stage_code = int(self._epoch_labels[ep_idx])
        stage_str = STAGE_NAMES.get(stage_code)
        return np.ascontiguousarray(window_uv, dtype=np.float32), elapsed_sec, self.total_night_sec, stage_str

    def next_chunk_realtime(self, n_samples: int = PACKET_SAMPLES) -> np.ndarray:
        """Return the next `(2, n_samples)` microvolt chunk for 1x real-time streaming."""
        if n_samples < 1:
            raise ValueError(f"n_samples must be positive, got {n_samples}")
        total = self._eeg_int16.shape[1]
        if total == 0:
            raise RuntimeError("Replay buffer is empty")

        indices = (self._sample_cursor + np.arange(n_samples, dtype=np.int64)) % total
        self._sample_cursor = int((self._sample_cursor + n_samples) % total)
        chunk = self._eeg_int16[:, indices].astype(np.float32) * UV_PER_LSB
        return np.ascontiguousarray(chunk, dtype=np.float32)


class VirtualPatientUDP:
    """Async UDP sender streaming packed 96-byte NB01 EEG packets."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = UDP_INGEST_PORT,
        mode: str = "silent_call",
        npz_path: str | Path = Path("models/overnight_replay_subject.npz"),
        seed: int = 42,
        intent: str = "calm",
        fault: str | None = None,
    ) -> None:
        if mode not in ("silent_call", "sleep_replay"):
            raise ValueError(f"mode must be 'silent_call' or 'sleep_replay', got {mode!r}")
        self.host = host
        self.port = int(port)
        self.mode = mode
        self.generator = SyntheticEEGGenerator(sfreq=float(SAMPLE_RATE_HZ), seed=seed, intent=intent, fault=fault)
        self.replay_stream = SleepReplayStream(npz_path=npz_path, seed=seed)
        self._seq = 0
        self._start_ms = int(time.monotonic() * 1000)
        self._running = False

    def next_samples(self) -> np.ndarray:
        """Pull the next 20-sample `(2, 20)` microvolt chunk for the configured mode."""
        if self.mode == "sleep_replay":
            return self.replay_stream.next_chunk_realtime(PACKET_SAMPLES)
        return self.generator.next_chunk(PACKET_SAMPLES)

    def build_packet(self) -> bytes:
        """Pack the next EEG chunk into a 96-byte `PATIENT_FRAME_STRUCT` datagram."""
        samples = self.next_samples()
        seq = self._seq & 0xFFFFFFFF
        ts_ms = (int(time.monotonic() * 1000) - self._start_ms) & 0xFFFFFFFF
        self._seq += 1
        flags = 1 if self.generator.fault is not None else 0
        return pack_patient_frame(
            seq=seq,
            timestamp_ms=ts_ms,
            samples_uv=samples,
            sample_rate_hz=SAMPLE_RATE_HZ,
            flags=flags,
        )

    def stop(self) -> None:
        """Signal the streaming loop to exit cleanly."""
        self._running = False

    async def run(self, duration_sec: float | None = None, interval_sec: float = 0.1) -> None:
        """Stream 20-sample NB01 UDP datagrams to `(host, port)` every `interval_sec`."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        self._running = True
        start = time.monotonic()
        next_tick = start
        try:
            while self._running:
                if duration_sec is not None and (time.monotonic() - start) >= duration_sec:
                    break
                payload = self.build_packet()
                sock.sendto(payload, (self.host, self.port))
                next_tick += interval_sec
                delay = next_tick - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    await asyncio.sleep(0)
        finally:
            self._running = False
            sock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroBeacon virtual patient UDP EEG streamer.")
    parser.add_argument("--mode", choices=["silent_call", "sleep_replay"], default="silent_call")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=UDP_INGEST_PORT)
    parser.add_argument("--intent", choices=list(VALID_INTENTS), default="calm")
    parser.add_argument(
        "--fault",
        choices=["lead_off_flatline", "lead_off_rail", "jaw_clench", "blink_burst"],
        default=None,
    )
    parser.add_argument("--npz", type=str, default="models/overnight_replay_subject.npz")
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()

    patient = VirtualPatientUDP(
        host=args.host,
        port=args.port,
        mode=args.mode,
        npz_path=args.npz,
        intent=args.intent,
        fault=args.fault,
    )
    try:
        asyncio.run(patient.run(duration_sec=args.duration))
    except KeyboardInterrupt:
        patient.stop()


if __name__ == "__main__":
    main()
