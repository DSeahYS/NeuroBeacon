"""FastAPI edge server, UDP EEG ingest/beacon loop, WebSocket telemetry, and calibration."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import socket
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
from scipy import signal

from ..config import (
    PACKET_SAMPLES,
    SAMPLE_RATE_HZ,
    UDP_INGEST_PORT,
    WINDOW_SAMPLES,
    RuntimeConfig,
)
from ..model.heads import RestHead, SilentCallHead
from ..model.state_machine import BrainStateProjector, NeuroBeaconStateMachine
from ..model.ubm_encoder import UBMEncoder
from ..protocol import BeaconCommand, BeaconMode, unpack_patient_frame
from ..signal.montage import get_mni305_positions
from ..signal.preprocess import ArtifactReport, check_artifacts, preprocess_eeg_window
from ..signal.ring_buffer import EEGRingBuffer
from ..sim.virtual_patient import VALID_FAULTS, VALID_INTENTS
from .replay_engine import WARMUP_PACKETS, ReplayEngine, ReplayMetadata, SourceMode

logger = logging.getLogger(__name__)


class CalibrationStatus(BaseModel):
    """Live Silent Call two-phase calibration state."""

    state: Literal["idle", "calm", "effort", "done", "error"] = "idle"
    phase: str | None = None
    elapsed_sec: float = 0.0
    remaining_sec: float = 0.0
    phase_sec: float = 60.0
    progress: float = 0.0
    n_calm: int = 0
    n_effort: int = 0
    calibrated: bool = False
    cv_accuracy: float | None = None
    error: str | None = None


class TelemetryMessage(BaseModel):
    """WebSocket payload delivered to connected nurse dashboards."""

    type: Literal["telemetry", "waveform"] = "telemetry"
    ts_ms: int
    source_mode: SourceMode
    montage: tuple[str, str]
    mni305_positions: list[list[float]]
    notch_hz: float
    packet_rate_hz: float
    dropped_packets: int
    buffer_fill_ratio: float
    inference_ms: float
    rest_head_loaded: bool
    waveform_uv: list[list[float]]
    beacon: BeaconCommand | None = None
    artifact: ArtifactReport | None = None
    projection_xy: list[float] | None = None
    calibration: CalibrationStatus
    replay: ReplayMetadata | None = None


class MontageRequest(BaseModel):
    channels: list[str] = Field(min_length=2, max_length=2)


class NotchRequest(BaseModel):
    notch_hz: float


class SourceRequest(BaseModel):
    mode: SourceMode


class SimStateRequest(BaseModel):
    intent: str | None = None
    fault: str | None = None


class BeaconTargetRequest(BaseModel):
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)


class CalibrateStartRequest(BaseModel):
    phase_sec: int = Field(default=60, ge=4, le=120)
    auto_sim_switch: bool = True


def _fallback_sleep_score(window_uv: np.ndarray, sfreq: float = float(SAMPLE_RATE_HZ)) -> float:
    """Estimate P(Asleep) via spectral delta+theta vs alpha+beta balance when RestHead is absent."""
    x = np.asarray(window_uv, dtype=np.float64)
    x = x - np.mean(x, axis=1, keepdims=True)
    nperseg = min(x.shape[1], max(32, int(round(sfreq * 2.0))))
    freqs, psd = signal.welch(x, fs=sfreq, nperseg=nperseg, axis=1)

    def _band(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs <= hi)
        if not np.any(mask):
            return 0.0
        return float(np.mean(np.trapezoid(psd[:, mask], freqs[mask], axis=1)))

    delta = _band(0.5, 4.0)
    theta = _band(4.0, 8.0)
    alpha = _band(8.0, 12.0)
    beta = _band(16.0, 30.0)
    log_ratio = np.log((delta + 0.5 * theta + 1e-6) / (alpha + 3.0 * beta + 1e-6))
    return float(1.0 / (1.0 + np.exp(-1.5 * (log_ratio - 2.35))))


class CalibrationController:
    """Two-phase (calm -> effort) collector that fits SilentCallHead on clean UBM embeddings."""

    def __init__(self, call_head: SilentCallHead) -> None:
        self.call_head = call_head
        self.state: Literal["idle", "calm", "effort", "done", "error"] = "idle"
        self.phase_sec: float = 60.0
        self.auto_sim_switch: bool = True
        self._started_at: float = 0.0
        self._phase_started_at: float = 0.0
        self._calm_embs: list[np.ndarray] = []
        self._effort_embs: list[np.ndarray] = []
        self._error: str | None = None

    @property
    def is_active(self) -> bool:
        return self.state in ("calm", "effort")

    def start(self, phase_sec: int, auto_sim_switch: bool) -> None:
        """Begin Phase 1 (calm) calibration."""
        now = time.monotonic()
        self.state = "calm"
        self.phase_sec = float(phase_sec)
        self.auto_sim_switch = bool(auto_sim_switch)
        self._started_at = now
        self._phase_started_at = now
        self._calm_embs = []
        self._effort_embs = []
        self._error = None

    def abort(self) -> None:
        """Cancel an active calibration session without modifying SilentCallHead."""
        self.state = "idle"
        self._calm_embs = []
        self._effort_embs = []
        self._error = None

    def reset(self) -> None:
        """Reset calibration progress and clear any fitted SilentCallHead weights."""
        self.abort()
        self.call_head.reset()

    def _in_transition_guard(self, phase_elapsed: float) -> bool:
        # Discard the initial sliding-window overlap when calibration phases are long enough.
        if self.phase_sec < 12.0:
            return False
        return phase_elapsed < min(6.0, 0.25 * self.phase_sec)

    def record_embedding(self, emb: np.ndarray) -> Literal["none", "enter_effort", "finished"]:
        """Record a clean embedding and return any phase transition event."""
        if not self.is_active:
            return "none"

        now = time.monotonic()
        phase_elapsed = now - self._phase_started_at
        if not self._in_transition_guard(phase_elapsed):
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            if self.state == "calm":
                self._calm_embs.append(vec)
            else:
                self._effort_embs.append(vec)

        if phase_elapsed < self.phase_sec:
            return "none"

        if self.state == "calm":
            if len(self._calm_embs) < 2:
                return "none"
            self.state = "effort"
            self._phase_started_at = now
            return "enter_effort"

        if len(self._effort_embs) < 2:
            return "none"

        try:
            self.call_head.fit(np.stack(self._calm_embs), np.stack(self._effort_embs))
            self.state = "done"
        except Exception as exc:
            self.state = "error"
            self._error = str(exc)
        return "finished"

    def status(self) -> CalibrationStatus:
        """Build a JSON-serializable calibration status snapshot."""
        now = time.monotonic()
        if self.state == "calm":
            phase_elapsed = now - self._phase_started_at
            remaining = max(0.0, (2.0 * self.phase_sec) - phase_elapsed)
            progress = min(0.5, 0.5 * phase_elapsed / max(1e-3, self.phase_sec))
            elapsed = phase_elapsed
        elif self.state == "effort":
            phase_elapsed = now - self._phase_started_at
            remaining = max(0.0, self.phase_sec - phase_elapsed)
            progress = min(1.0, 0.5 + 0.5 * phase_elapsed / max(1e-3, self.phase_sec))
            elapsed = self.phase_sec + phase_elapsed
        elif self.state == "done":
            remaining = 0.0
            progress = 1.0
            elapsed = 2.0 * self.phase_sec
        else:
            remaining = 0.0
            progress = 0.0
            elapsed = 0.0

        return CalibrationStatus(
            state=self.state,
            phase=self.state if self.is_active else None,
            elapsed_sec=round(elapsed, 2),
            remaining_sec=round(remaining, 2),
            phase_sec=self.phase_sec,
            progress=round(progress, 3),
            n_calm=len(self._calm_embs),
            n_effort=len(self._effort_embs),
            calibrated=self.call_head.is_calibrated,
            cv_accuracy=self.call_head.cv_accuracy,
            error=self._error,
        )


class _UDPIngestProtocol(asyncio.DatagramProtocol):
    def __init__(self, engine: NeuroBeaconEngine) -> None:
        self._engine = engine

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        self._engine.handle_udp_datagram(data)


class NeuroBeaconEngine:
    """Core async runtime owning UDP ingest, inference loop, calibration, and WS fan-out."""

    def __init__(
        self,
        config: RuntimeConfig | None = None,
        udp_ingest_port: int = UDP_INGEST_PORT,
        udp_beacon_port: int | None = None,
        load_ubm: bool = True,
        models_dir: str | Path = "models",
        auto_start_source: SourceMode = "sim_silent_call",
    ) -> None:
        self.config = config.model_copy() if config is not None else RuntimeConfig()
        if udp_beacon_port is not None:
            self.config.beacon_port = int(udp_beacon_port)
        self.udp_ingest_port = int(udp_ingest_port)
        self.load_ubm = bool(load_ubm)
        self.models_dir = Path(models_dir)

        self.ring_buffer = EEGRingBuffer(n_channels=2, capacity=WINDOW_SAMPLES)
        self.state_machine = NeuroBeaconStateMachine(montage=self.config.montage)
        self.call_head = SilentCallHead()
        self.calibration = CalibrationController(self.call_head)
        self.replay_engine = ReplayEngine(
            npz_path=self.models_dir / "overnight_replay_subject.npz",
            ingest_host="127.0.0.1",
            ingest_port=self.udp_ingest_port,
            initial_mode=auto_start_source,
        )

        self.encoder: UBMEncoder | None = None
        self.rest_head: RestHead | None = None
        self.projector: BrainStateProjector | None = None
        self.benchmark: dict[str, Any] | None = None
        self.rest_head_loaded = False
        self._rest_head_mtime: float | None = None
        self._benchmark_mtime: float | None = None
        self._replay_mtime: float | None = None

        self._mni_positions = get_mni305_positions(self.config.montage)
        self._packet_times: deque[float] = deque(maxlen=400)
        self._pending_waveform: deque[np.ndarray] = deque(maxlen=20)
        self._last_ws_broadcast: float = 0.0
        self._waveform_flush_scheduled = False

        self._ws_clients: set[WebSocket] = set()
        self._beacon_sock: socket.socket | None = None
        self._ingest_transport: asyncio.DatagramTransport | None = None
        self._inference_task: asyncio.Task[None] | None = None
        self._wake_event: asyncio.Event | None = None
        self._running = False
        self._seq = 0

        self.last_command: BeaconCommand | None = None
        self.last_artifact: ArtifactReport | None = None
        self.last_projection_xy: list[float] | None = None
        self.last_replay_meta: ReplayMetadata | None = None
        self.last_telemetry: TelemetryMessage | None = None
        self.last_inference_ms: float = 0.0

    def _maybe_reload_artifacts(self) -> None:
        head_path = self.models_dir / f"rest_head_{self.config.model_size}.joblib"
        if head_path.is_file():
            mtime = head_path.stat().st_mtime
            if self._rest_head_mtime != mtime:
                head, meta = RestHead.load(head_path)
                self.rest_head = head
                self.rest_head_loaded = True
                self._rest_head_mtime = mtime
                rep = meta.get("representation")
                if self.encoder is not None and rep in ("registers", "tokens"):
                    self.encoder.set_representation(rep)
                proj_data = meta.get("projector")
                if isinstance(proj_data, dict):
                    self.projector = BrainStateProjector.from_dict(proj_data)

        bench_path = self.models_dir / "sleep_edf_benchmark.json"
        if bench_path.is_file():
            mtime = bench_path.stat().st_mtime
            if self._benchmark_mtime != mtime:
                self.benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
                self._benchmark_mtime = mtime

        replay_path = self.models_dir / "overnight_replay_subject.npz"
        if replay_path.is_file():
            mtime = replay_path.stat().st_mtime
            if self._replay_mtime is not None and self._replay_mtime != mtime:
                self.replay_engine.reload_replay_stream()
            self._replay_mtime = mtime

    def ensure_models_loaded(self) -> None:
        """Load UBM encoder and optional offline Sleep-EDF artifacts synchronously."""
        if self.load_ubm and self.encoder is None:
            self.encoder = UBMEncoder(model_size=self.config.model_size)
        self._maybe_reload_artifacts()

    async def start(self) -> None:
        """Bind UDP sockets, load models, and launch replay + inference background loops."""
        if self._running:
            return
        await asyncio.to_thread(self.ensure_models_loaded)

        loop = asyncio.get_running_loop()
        self._wake_event = asyncio.Event()
        self._beacon_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._beacon_sock.setblocking(False)

        transport, _ = await loop.create_datagram_endpoint(
            lambda: _UDPIngestProtocol(self),
            local_addr=("0.0.0.0", self.udp_ingest_port),
        )
        self._ingest_transport = transport
        self._running = True

        await self.replay_engine.start(warmup_sim=True)
        self._inference_task = asyncio.create_task(self._inference_loop())

    async def stop(self) -> None:
        """Tear down inference loop, replay stream, and UDP sockets cleanly."""
        self._running = False
        if self._wake_event is not None:
            self._wake_event.set()
        if self._inference_task is not None:
            self._inference_task.cancel()
            try:
                await self._inference_task
            except asyncio.CancelledError:
                pass
            self._inference_task = None

        await self.replay_engine.stop()

        if self._ingest_transport is not None:
            self._ingest_transport.close()
            self._ingest_transport = None
        if self._beacon_sock is not None:
            self._beacon_sock.close()
            self._beacon_sock = None

    def _packet_rate_hz(self) -> float:
        now = time.monotonic()
        while self._packet_times and (now - self._packet_times[0]) > 2.0:
            self._packet_times.popleft()
        if not self._packet_times:
            return 0.0
        span = max(0.2, now - self._packet_times[0])
        return round(len(self._packet_times) / span, 2)

    def handle_udp_datagram(self, data: bytes) -> None:
        """Unpack an incoming 96-byte NB01 packet and push it into the ring buffer."""
        if self.replay_engine.source_mode == "sleep_replay_60x":
            return
        try:
            frame = unpack_patient_frame(data)
        except ValueError:
            return

        self.ring_buffer.append(frame.samples_uv, seq=frame.seq)
        self._packet_times.append(time.monotonic())
        self._pending_waveform.append(frame.samples_uv)

        if not self._ws_clients or self._waveform_flush_scheduled:
            return
        now = time.monotonic()
        delay = max(0.0, 0.095 - (now - self._last_ws_broadcast))
        self._waveform_flush_scheduled = True
        loop = asyncio.get_running_loop()
        loop.call_later(delay, lambda: asyncio.create_task(self._flush_waveform_ws()))

    async def _flush_waveform_ws(self) -> None:
        self._waveform_flush_scheduled = False
        if not self._ws_clients or not self._pending_waveform:
            return
        chunks = list(self._pending_waveform)
        self._pending_waveform.clear()
        merged = np.concatenate(chunks, axis=1)
        if merged.shape[1] > 200:
            merged = merged[:, -200:]
        msg = self._build_telemetry_message("waveform", merged)
        await self._broadcast_ws(msg)

    def _build_telemetry_message(
        self, msg_type: Literal["telemetry", "waveform"], waveform: np.ndarray
    ) -> TelemetryMessage:
        fill = 1.0 if self.replay_engine.source_mode == "sleep_replay_60x" else (
            1.0 if self.ring_buffer.is_ready() else min(1.0, self.ring_buffer.total_samples / WINDOW_SAMPLES)
        )
        return TelemetryMessage(
            type=msg_type,
            ts_ms=int(time.time() * 1000),
            source_mode=self.replay_engine.source_mode,
            montage=tuple(self.config.montage),  # type: ignore[arg-type]
            mni305_positions=self._mni_positions.tolist(),
            notch_hz=self.config.notch_hz,
            packet_rate_hz=self._packet_rate_hz(),
            dropped_packets=self.ring_buffer.dropped_packets,
            buffer_fill_ratio=round(float(fill), 3),
            inference_ms=round(self.last_inference_ms, 2),
            rest_head_loaded=self.rest_head_loaded,
            waveform_uv=np.round(waveform, 3).tolist(),
            beacon=self.last_command,
            artifact=self.last_artifact,
            projection_xy=self.last_projection_xy,
            calibration=self.calibration.status(),
            replay=self.last_replay_meta,
        )

    async def _broadcast_ws(self, msg: TelemetryMessage) -> None:
        if not self._ws_clients:
            return
        self._last_ws_broadcast = time.monotonic()
        payload = msg.model_dump_json()
        stale: list[WebSocket] = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_text(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self._ws_clients.discard(ws)

    def _send_beacon_udp(self, cmd: BeaconCommand) -> None:
        if self._beacon_sock is None:
            return
        payload = cmd.model_dump_json().encode("utf-8")
        try:
            self._beacon_sock.sendto(payload, (self.config.beacon_host, self.config.beacon_port))
        except OSError:
            pass

    def _run_model_inference(
        self,
        window_uv: np.ndarray,
        mni_positions: np.ndarray,
        notch_hz: float,
        apply_both_notches: bool,
    ) -> tuple[np.ndarray | None, float, float | None]:
        preprocessed = preprocess_eeg_window(
            window_uv,
            sfreq=float(SAMPLE_RATE_HZ),
            notch_hz=notch_hz,
            apply_both_notches=apply_both_notches,
        )
        emb: np.ndarray | None = None
        inf_ms = 0.0
        if self.encoder is not None:
            emb = self.encoder.embed(preprocessed, mni_positions)[0]
            inf_ms = self.encoder.last_latency_ms

        if self.rest_head is not None and emb is not None:
            p_asleep_raw = self.rest_head.predict_proba_asleep(emb)
        else:
            p_asleep_raw = _fallback_sleep_score(window_uv, sfreq=float(SAMPLE_RATE_HZ))

        return emb, p_asleep_raw, inf_ms

    def _check_window_artifacts(self, window_uv: np.ndarray, source_mode: SourceMode) -> ArtifactReport:
        report = check_artifacts(window_uv)
        if report.ok and source_mode != "sleep_replay_60x":
            recent_1s = window_uv[:, -int(SAMPLE_RATE_HZ) :]
            recent_report = check_artifacts(recent_1s)
            if recent_report.flatline:
                return recent_report
        return report

    async def _handle_calibration_event(self, event: Literal["none", "enter_effort", "finished"]) -> None:
        if event == "none":
            return
        if self.replay_engine.source_mode != "sim_silent_call" or not self.calibration.auto_sim_switch:
            return
        if event == "enter_effort":
            self.replay_engine.set_sim_state(intent="effort", fault=None)
            if self.calibration.phase_sec < 10.0:
                await self.replay_engine.send_sim_burst(WARMUP_PACKETS)
        elif event == "finished":
            self.replay_engine.set_sim_state(intent="calm", fault=None)
            await self.replay_engine.send_sim_burst(WARMUP_PACKETS)

    async def _step_once(self) -> None:
        self._maybe_reload_artifacts()
        source_mode = self.replay_engine.source_mode
        if source_mode == "sleep_replay_60x":
            window_uv, replay_meta = self.replay_engine.step_replay_60x()
            waveform = window_uv[:, -200:]
        else:
            if not self.ring_buffer.is_ready():
                return
            window_uv = self.ring_buffer.get_window()
            replay_meta = None
            waveform = window_uv[:, -PACKET_SAMPLES:]

        artifact = self._check_window_artifacts(window_uv, source_mode)
        emb: np.ndarray | None = None
        p_asleep_raw: float | None = None
        p_call_raw: float | None = None
        projection_xy: list[float] | None = None

        if artifact.ok:
            mni_pos = self._mni_positions.copy()
            notch_hz = self.config.notch_hz
            apply_both = self.config.apply_both_notches
            emb, p_asleep_raw, inf_ms = await asyncio.to_thread(
                self._run_model_inference,
                window_uv,
                mni_pos,
                notch_hz,
                apply_both,
            )
            self.last_inference_ms = float(inf_ms or 0.0)

            if self.calibration.is_active and source_mode != "sleep_replay_60x" and emb is not None:
                event = self.calibration.record_embedding(emb)
                await self._handle_calibration_event(event)

            if self.call_head.is_calibrated and emb is not None:
                p_call_raw = self.call_head.predict_proba_call(emb)
            if self.projector is not None and emb is not None:
                x_val, y_val = self.projector.project(emb)
                projection_xy = [float(x_val), float(y_val)]

        now_ms = int(time.time() * 1000) & 0xFFFFFFFF
        cmd = self.state_machine.step(
            artifact=artifact,
            p_asleep_raw=p_asleep_raw,
            p_call_raw=p_call_raw,
            calibrated=self.call_head.is_calibrated,
            calibrating=self.calibration.is_active,
            seq=self._seq,
            ts_ms=now_ms,
        )
        self._seq += 1

        self.last_command = cmd
        self.last_artifact = artifact
        self.last_projection_xy = projection_xy
        self.last_replay_meta = replay_meta

        self._send_beacon_udp(cmd)
        self._pending_waveform.clear()
        msg = self._build_telemetry_message("telemetry", waveform)
        self.last_telemetry = msg
        await self._broadcast_ws(msg)

    async def _inference_loop(self) -> None:
        assert self._wake_event is not None
        while self._running:
            step_start = time.monotonic()
            try:
                await self._step_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Inference loop step failed")

            interval = 0.5 if self.replay_engine.source_mode == "sleep_replay_60x" else 1.0
            remaining = max(0.02, interval - (time.monotonic() - step_start))
            self._wake_event.clear()
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                pass

    def set_montage(self, channels: list[str]) -> list[list[float]]:
        """Hot-swap the 2-channel 10-20 montage and cached MNI305 coordinates."""
        pos = get_mni305_positions(channels)
        pair = (channels[0], channels[1])
        self.config.montage = pair
        self.state_machine.montage = pair
        self._mni_positions = pos
        if self._wake_event is not None:
            self._wake_event.set()
        return pos.tolist()

    def set_notch(self, notch_hz: float) -> float:
        """Update mains notch filter frequency (50 or 60 Hz)."""
        if notch_hz not in (50.0, 60.0):
            raise ValueError(f"notch_hz must be 50 or 60, got {notch_hz}")
        self.config.notch_hz = float(notch_hz)
        return self.config.notch_hz

    async def set_source(self, mode: SourceMode) -> SourceMode:
        """Switch active signal source mode and reset transient state when needed."""
        prev_mode = self.replay_engine.source_mode
        changed = await self.replay_engine.set_mode(mode, warmup_sim=True)
        if changed:
            if prev_mode == "sleep_replay_60x" or mode == "sleep_replay_60x":
                self.ring_buffer.reset()
                self.state_machine.reset()
                self._pending_waveform.clear()
            if mode != "sleep_replay_60x":
                self.last_replay_meta = None
            if mode == "sleep_replay_60x" and self.calibration.is_active:
                self.calibration.abort()
        if self._wake_event is not None:
            self._wake_event.set()
        return self.replay_engine.source_mode

    def set_sim_state(
        self, intent: str | None = None, fault: str | None = ...  # type: ignore[assignment]
    ) -> tuple[str, str | None]:
        """Update synthetic EEG generator intent and/or fault injection mode."""
        self.replay_engine.set_sim_state(intent=intent, fault=fault)
        if self._wake_event is not None:
            self._wake_event.set()
        gen = self.replay_engine.generator
        return gen.intent, gen.fault

    def set_beacon_target(self, host: str, port: int) -> dict[str, Any]:
        """Redirect hallway beacon UDP output to a new host/port."""
        self.config.beacon_host = host
        self.config.beacon_port = int(port)
        return {"host": self.config.beacon_host, "port": self.config.beacon_port}

    async def acknowledge_call(self) -> None:
        """Clear an active Silent Call alert and broadcast updated AWAKE telemetry."""
        self.state_machine.acknowledge_call()
        if self.last_command is not None and self.last_command.mode == BeaconMode.CALL_ASSIST:
            updated = self.last_command.model_copy(
                update={
                    "mode": BeaconMode.AWAKE,
                    "confidence": round(1.0 - self.last_command.p_asleep, 4),
                    "latch_count": 0,
                    "ts_ms": int(time.time() * 1000) & 0xFFFFFFFF,
                }
            )
            self.last_command = updated
            self._send_beacon_udp(updated)
            waveform = self.ring_buffer.get_recent(PACKET_SAMPLES)
            if waveform.shape[1] == 0:
                waveform = np.zeros((2, PACKET_SAMPLES), dtype=np.float32)
            msg = self._build_telemetry_message("telemetry", waveform)
            self.last_telemetry = msg
            await self._broadcast_ws(msg)

    async def start_calibration(self, phase_sec: int, auto_sim_switch: bool = True) -> CalibrationStatus:
        """Start two-phase Silent Call calibration."""
        if self.replay_engine.source_mode == "sleep_replay_60x":
            raise ValueError("Cannot calibrate during overnight sleep replay")
        self.calibration.start(phase_sec=phase_sec, auto_sim_switch=auto_sim_switch)
        if self.replay_engine.source_mode == "sim_silent_call" and auto_sim_switch:
            self.replay_engine.set_sim_state(intent="calm", fault=None)
            await self.replay_engine.send_sim_burst(WARMUP_PACKETS)
        if self._wake_event is not None:
            self._wake_event.set()
        return self.calibration.status()

    def abort_calibration(self) -> CalibrationStatus:
        """Abort active calibration and restore simulator intent if needed."""
        was_auto = self.calibration.auto_sim_switch
        self.calibration.abort()
        if self.replay_engine.source_mode == "sim_silent_call" and was_auto:
            self.replay_engine.set_sim_state(intent="calm", fault=None)
        if self._wake_event is not None:
            self._wake_event.set()
        return self.calibration.status()

    def reset_calibration(self) -> CalibrationStatus:
        """Clear SilentCallHead weights and active call latch."""
        self.calibration.reset()
        self.state_machine.acknowledge_call()
        if self._wake_event is not None:
            self._wake_event.set()
        return self.calibration.status()

    def health_payload(self) -> dict[str, Any]:
        """Return system readiness, model info, benchmark metrics, and scatter references."""
        self._maybe_reload_artifacts()
        reference_scatter: dict[str, Any] | None = None
        if self.projector is not None:
            reference_scatter = {
                "points": self.projector.ref_points.tolist(),
                "labels": list(self.projector.ref_labels),
            }
        return {
            "status": "ok",
            "model_size": self.config.model_size,
            "representation": self.encoder.representation if self.encoder is not None else "none",
            "device": str(self.encoder.device) if self.encoder is not None else "none",
            "inference_ms": round(self.last_inference_ms, 2),
            "rest_head_loaded": self.rest_head_loaded,
            "replay_available": self.replay_engine.replay_stream is not None,
            "calibrated": self.call_head.is_calibrated,
            "cv_accuracy": self.call_head.cv_accuracy,
            "source_mode": self.replay_engine.source_mode,
            "montage": list(self.config.montage),
            "mni305_positions": self._mni_positions.tolist(),
            "notch_hz": self.config.notch_hz,
            "beacon_target": {
                "host": self.config.beacon_host,
                "port": self.config.beacon_port,
            },
            "benchmark": self.benchmark,
            "reference_scatter": reference_scatter,
        }


def create_app(
    config: RuntimeConfig | None = None,
    udp_ingest_port: int = UDP_INGEST_PORT,
    udp_beacon_port: int | None = None,
    load_ubm: bool = True,
    models_dir: str | Path = "models",
    auto_start_source: SourceMode = "sim_silent_call",
    dashboard_dist_dir: str | Path = "dashboard/dist",
) -> FastAPI:
    """Create a configured FastAPI NeuroBeacon application instance."""
    engine = NeuroBeaconEngine(
        config=config,
        udp_ingest_port=udp_ingest_port,
        udp_beacon_port=udp_beacon_port,
        load_ubm=load_ubm,
        models_dir=models_dir,
        auto_start_source=auto_start_source,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    fastapi_app = FastAPI(title="NeuroBeacon Edge Server", lifespan=lifespan)
    fastapi_app.state.engine = engine

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        return engine.health_payload()

    @fastapi_app.post("/api/montage")
    async def post_montage(req: MontageRequest) -> dict[str, Any]:
        try:
            positions = engine.set_montage(req.channels)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "status": "ok",
            "montage": list(engine.config.montage),
            "mni305_positions": positions,
        }

    @fastapi_app.post("/api/notch")
    async def post_notch(req: NotchRequest) -> dict[str, Any]:
        try:
            notch_hz = engine.set_notch(req.notch_hz)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"status": "ok", "notch_hz": notch_hz}

    @fastapi_app.post("/api/source")
    async def post_source(req: SourceRequest) -> dict[str, Any]:
        mode = await engine.set_source(req.mode)
        return {"status": "ok", "source_mode": mode}

    @fastapi_app.post("/api/sim/state")
    async def post_sim_state(req: SimStateRequest) -> dict[str, Any]:
        if "intent" in req.model_fields_set and req.intent not in VALID_INTENTS:
            raise HTTPException(
                status_code=400,
                detail=f"intent must be one of {VALID_INTENTS}, got {req.intent!r}",
            )
        if "fault" in req.model_fields_set and req.fault not in VALID_FAULTS:
            raise HTTPException(
                status_code=400,
                detail=f"fault must be one of {VALID_FAULTS}, got {req.fault!r}",
            )
        fault_arg: Any = req.fault if "fault" in req.model_fields_set else ...
        intent_arg = req.intent if "intent" in req.model_fields_set else None
        intent, fault = engine.set_sim_state(intent=intent_arg, fault=fault_arg)
        return {"status": "ok", "intent": intent, "fault": fault}

    @fastapi_app.post("/api/beacon/target")
    async def post_beacon_target(req: BeaconTargetRequest) -> dict[str, Any]:
        target = engine.set_beacon_target(req.host, req.port)
        return {"status": "ok", "beacon_target": target}

    @fastapi_app.post("/api/call/acknowledge")
    async def post_call_acknowledge() -> dict[str, Any]:
        await engine.acknowledge_call()
        return {
            "status": "ok",
            "call_active": engine.state_machine.call_active,
            "latch_count": engine.state_machine.latch_count,
        }

    @fastapi_app.post("/api/calibrate/start")
    async def post_calibrate_start(req: CalibrateStartRequest) -> dict[str, Any]:
        try:
            status = await engine.start_calibration(
                phase_sec=req.phase_sec, auto_sim_switch=req.auto_sim_switch
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return status.model_dump()

    @fastapi_app.get("/api/calibrate/status")
    async def get_calibrate_status() -> dict[str, Any]:
        return engine.calibration.status().model_dump()

    @fastapi_app.post("/api/calibrate/abort")
    async def post_calibrate_abort() -> dict[str, Any]:
        return engine.abort_calibration().model_dump()

    @fastapi_app.post("/api/calibrate/reset")
    async def post_calibrate_reset() -> dict[str, Any]:
        return engine.reset_calibration().model_dump()

    @fastapi_app.websocket("/ws/telemetry")
    async def ws_telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        engine._ws_clients.add(websocket)
        try:
            if engine.last_telemetry is not None:
                await websocket.send_text(engine.last_telemetry.model_dump_json())
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            engine._ws_clients.discard(websocket)

    dist_path = Path(dashboard_dist_dir)
    if (dist_path / "index.html").is_file():
        fastapi_app.mount(
            "/", StaticFiles(directory=str(dist_path), html=True), name="dashboard"
        )

    return fastapi_app


app = create_app()
