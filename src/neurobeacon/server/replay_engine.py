"""Source-mode orchestration for live UDP, 60x Sleep-EDF replay, and Silent Call sim."""

from __future__ import annotations

import asyncio
from pathlib import Path
import socket
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel

from ..config import PACKET_SAMPLES, SAMPLE_RATE_HZ, UDP_INGEST_PORT, WINDOW_SAMPLES
from ..protocol import pack_patient_frame
from ..sim.virtual_patient import SleepReplayStream, SyntheticEEGGenerator

SourceMode = Literal["live_udp", "sleep_replay_60x", "sim_silent_call"]
VALID_SOURCE_MODES: tuple[str, ...] = ("live_udp", "sleep_replay_60x", "sim_silent_call")
WARMUP_PACKETS = WINDOW_SAMPLES // PACKET_SAMPLES


class ReplayMetadata(BaseModel):
    """Overnight Sleep-EDF replay progress and ground-truth stage metadata."""

    active: bool = True
    subject_id: str
    elapsed_night_sec: float
    total_night_sec: float
    ground_truth_stage: str | None = None
    epoch_index: int
    total_epochs: int


class ReplayEngine:
    """Coordinates live UDP ingest, 60x overnight Sleep-EDF replay, and 100ms UDP simulation."""

    def __init__(
        self,
        npz_path: str | Path = Path("models/overnight_replay_subject.npz"),
        ingest_host: str = "127.0.0.1",
        ingest_port: int = UDP_INGEST_PORT,
        initial_mode: SourceMode = "sim_silent_call",
        seed: int = 42,
    ) -> None:
        if initial_mode not in VALID_SOURCE_MODES:
            raise ValueError(
                f"initial_mode must be one of {VALID_SOURCE_MODES}, got {initial_mode!r}"
            )
        self.npz_path = Path(npz_path)
        self.ingest_host = ingest_host
        self.ingest_port = int(ingest_port)
        self.source_mode: SourceMode = initial_mode
        self.generator = SyntheticEEGGenerator(sfreq=float(SAMPLE_RATE_HZ), seed=seed)
        self.replay_stream = SleepReplayStream(npz_path=self.npz_path, seed=seed)

        self._seq = 0
        self._start_ms = int(time.monotonic() * 1000)
        self._sim_task: asyncio.Task[None] | None = None
        self._sim_sock: socket.socket | None = None
        self._started = False

    def _ensure_sock(self) -> socket.socket:
        if self._sim_sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setblocking(False)
            self._sim_sock = sock
        return self._sim_sock

    def _next_udp_payload(self) -> bytes:
        chunk = self.generator.next_chunk(PACKET_SAMPLES)
        seq = self._seq & 0xFFFFFFFF
        ts_ms = (int(time.monotonic() * 1000) - self._start_ms) & 0xFFFFFFFF
        self._seq += 1
        flags = 1 if self.generator.fault is not None else 0
        return pack_patient_frame(
            seq=seq,
            timestamp_ms=ts_ms,
            samples_uv=chunk,
            sample_rate_hz=SAMPLE_RATE_HZ,
            flags=flags,
        )

    async def send_sim_burst(self, n_packets: int) -> None:
        """Send `n_packets` packed NB01 UDP frames to the local ingest socket."""
        if n_packets <= 0:
            return
        sock = self._ensure_sock()
        target = (self.ingest_host, self.ingest_port)
        for idx in range(n_packets):
            sock.sendto(self._next_udp_payload(), target)
            if (idx + 1) % 20 == 0:
                await asyncio.sleep(0.002)
        await asyncio.sleep(0.002)

    async def _sim_udp_loop(self) -> None:
        sock = self._ensure_sock()
        target = (self.ingest_host, self.ingest_port)
        interval_sec = PACKET_SAMPLES / float(SAMPLE_RATE_HZ)
        next_tick = time.monotonic()
        while self.source_mode == "sim_silent_call":
            sock.sendto(self._next_udp_payload(), target)
            next_tick += interval_sec
            delay = next_tick - time.monotonic()
            if delay > 0.0:
                await asyncio.sleep(delay)
            else:
                next_tick = time.monotonic()
                await asyncio.sleep(0)

    async def _start_sim_task(self, warmup: bool) -> None:
        await self._stop_sim_task()
        if warmup:
            await self.send_sim_burst(WARMUP_PACKETS)
        self._sim_task = asyncio.create_task(self._sim_udp_loop())

    async def _stop_sim_task(self) -> None:
        if self._sim_task is not None:
            self._sim_task.cancel()
            try:
                await self._sim_task
            except asyncio.CancelledError:
                pass
            self._sim_task = None

    async def start(self, warmup_sim: bool = True) -> None:
        """Start background streaming for the configured initial source mode."""
        self._started = True
        if self.source_mode == "sim_silent_call":
            await self._start_sim_task(warmup=warmup_sim)

    async def stop(self) -> None:
        """Stop any background simulation tasks and release the UDP sender socket."""
        self._started = False
        await self._stop_sim_task()
        if self._sim_sock is not None:
            self._sim_sock.close()
            self._sim_sock = None

    async def set_mode(self, mode: SourceMode, warmup_sim: bool = True) -> bool:
        """Switch active source mode and return True if the mode changed."""
        if mode not in VALID_SOURCE_MODES:
            raise ValueError(f"mode must be one of {VALID_SOURCE_MODES}, got {mode!r}")
        changed = mode != self.source_mode
        if not changed and (mode != "sim_silent_call" or self._sim_task is not None):
            return False

        await self._stop_sim_task()
        self.source_mode = mode
        if mode == "sleep_replay_60x":
            self.replay_stream.reset()
        elif mode == "sim_silent_call" and self._started:
            await self._start_sim_task(warmup=warmup_sim)
        return changed

    def set_sim_state(
        self, intent: str | None = None, fault: str | None = ...  # type: ignore[assignment]
    ) -> None:
        """Update synthetic EEG generator intent and/or fault mode."""
        self.generator.set_state(intent=intent, fault=fault)

    def step_replay_60x(self) -> tuple[np.ndarray, ReplayMetadata]:
        """Advance one 30s epoch at 60x speed and return `(window_uv, ReplayMetadata)`."""
        window_uv, elapsed_sec, total_sec, stage = self.replay_stream.next_window_60x()
        meta = ReplayMetadata(
            active=True,
            subject_id=self.replay_stream.subject_id,
            elapsed_night_sec=elapsed_sec,
            total_night_sec=total_sec,
            ground_truth_stage=stage,
            epoch_index=self.replay_stream.epoch_index,
            total_epochs=self.replay_stream.n_epochs,
        )
        return window_uv, meta

    def reload_replay_stream(self) -> None:
        """Reload the SleepReplayStream from disk if the npz file was added or updated."""
        self.replay_stream = SleepReplayStream(npz_path=self.npz_path)
