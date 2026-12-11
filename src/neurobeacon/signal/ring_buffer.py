"""Thread-safe circular EEG buffer with packet loss tracking."""

import threading

import numpy as np

from ..config import WINDOW_SAMPLES


class EEGRingBuffer:
    """Fixed-capacity rolling buffer storing (n_channels, capacity) EEG samples."""

    def __init__(self, n_channels: int = 2, capacity: int = WINDOW_SAMPLES) -> None:
        if n_channels < 1 or capacity < 1:
            raise ValueError("n_channels and capacity must be positive")
        self.n_channels = n_channels
        self.capacity = capacity
        self._lock = threading.Lock()
        self._buffer = np.zeros((n_channels, capacity), dtype=np.float32)
        self._write_idx = 0
        self._filled = 0
        self._total_samples = 0
        self._packet_count = 0
        self._dropped_packets = 0
        self._last_seq: int | None = None

    def append(self, samples_uv: np.ndarray, seq: int | None = None) -> None:
        """Append a (n_channels, N) chunk of microvolt samples and track sequence gaps."""
        arr = np.asarray(samples_uv, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != self.n_channels:
            raise ValueError(
                f"Expected shape ({self.n_channels}, N), got {arr.shape}"
            )
        n = int(arr.shape[1])

        with self._lock:
            if seq is not None:
                if self._last_seq is not None and seq > self._last_seq + 1:
                    self._dropped_packets += seq - self._last_seq - 1
                if self._last_seq is None or seq > self._last_seq or seq == 0:
                    self._last_seq = seq

            if n >= self.capacity:
                self._buffer[:, :] = arr[:, -self.capacity :]
                self._write_idx = 0
                self._filled = self.capacity
            elif n > 0:
                first = min(n, self.capacity - self._write_idx)
                self._buffer[:, self._write_idx : self._write_idx + first] = arr[
                    :, :first
                ]
                rem = n - first
                if rem > 0:
                    self._buffer[:, :rem] = arr[:, first:]
                self._write_idx = (self._write_idx + n) % self.capacity
                self._filled = min(self.capacity, self._filled + n)

            self._total_samples += n
            self._packet_count += 1

    def is_ready(self) -> bool:
        """Return True once the ring buffer holds at least `capacity` samples."""
        with self._lock:
            return self._filled >= self.capacity

    def get_window(self) -> np.ndarray:
        """Return a chronological (n_channels, capacity) float32 copy of the buffer."""
        with self._lock:
            # Because _buffer starts zeroed and _write_idx == _filled prior to wraparound,
            # concatenating [_write_idx:] then [:_write_idx] is chronological in all states.
            return np.concatenate(
                (self._buffer[:, self._write_idx :], self._buffer[:, : self._write_idx]),
                axis=1,
            ).astype(np.float32, copy=True)

    def get_recent(self, n_samples: int) -> np.ndarray:
        """Return up to the most recent `n_samples` in chronological order."""
        if n_samples < 0:
            raise ValueError(f"n_samples must be non-negative, got {n_samples}")
        with self._lock:
            k = min(n_samples, self._filled)
            if k == 0:
                return np.empty((self.n_channels, 0), dtype=np.float32)
            if k <= self._write_idx:
                return self._buffer[:, self._write_idx - k : self._write_idx].copy()
            rem = k - self._write_idx
            return np.concatenate(
                (self._buffer[:, self.capacity - rem :], self._buffer[:, : self._write_idx]),
                axis=1,
            ).astype(np.float32, copy=True)

    def reset(self) -> None:
        """Clear all stored samples and reset packet statistics."""
        with self._lock:
            self._buffer.fill(0.0)
            self._write_idx = 0
            self._filled = 0
            self._total_samples = 0
            self._packet_count = 0
            self._dropped_packets = 0
            self._last_seq = None

    @property
    def total_samples(self) -> int:
        with self._lock:
            return self._total_samples

    @property
    def packet_count(self) -> int:
        with self._lock:
            return self._packet_count

    @property
    def dropped_packets(self) -> int:
        with self._lock:
            return self._dropped_packets
