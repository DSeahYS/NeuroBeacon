"""Unit and end-to-end tests for EEG simulators, replay engine, and FastAPI server."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Callable

from fastapi.testclient import TestClient
import numpy as np
import pytest

from neurobeacon.config import PACKET_SAMPLES, SAMPLE_RATE_HZ, WINDOW_SAMPLES
from neurobeacon.model.heads import RestHead
from neurobeacon.model.state_machine import BrainStateProjector
from neurobeacon.protocol import (
    PATIENT_FRAME_STRUCT,
    BeaconCommand,
    BeaconMode,
    pack_patient_frame,
    unpack_patient_frame,
)
from neurobeacon.server.app import TelemetryMessage, create_app
from neurobeacon.signal.montage import get_mni305_positions
from neurobeacon.signal.preprocess import check_artifacts
from neurobeacon.sim.virtual_beacon import (
    format_beacon_status,
    run_beacon_listener,
)
from neurobeacon.sim.virtual_patient import (
    SleepReplayStream,
    SyntheticEEGGenerator,
    VirtualPatientUDP,
)
from neurobeacon.training.sleep_edf import save_overnight_replay


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _BeaconUDPCatcher:
    """Background UDP listener capturing BeaconCommand packets sent by the server."""

    def __init__(self, port: int) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", port))
        self._sock.settimeout(0.2)
        self._stop = threading.Event()
        self.commands: list[BeaconCommand] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "_BeaconUDPCatcher":
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                cmd = BeaconCommand.model_validate_json(data.decode("utf-8"))
            except Exception:
                continue
            with self._lock:
                self.commands.append(cmd)

    def wait_for(
        self, predicate: Callable[[BeaconCommand], bool], timeout: float = 15.0
    ) -> BeaconCommand:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                for cmd in reversed(self.commands):
                    if predicate(cmd):
                        return cmd
            time.sleep(0.05)
        with self._lock:
            seen = [c.mode.value for c in self.commands[-10:]]
        raise AssertionError(f"Timed out waiting for UDP BeaconCommand; last modes={seen}")

    def close(self) -> None:
        self._stop.set()
        self._sock.close()
        self._thread.join(timeout=1.0)


def _ws_wait_until(
    ws: Any,
    predicate: Callable[[dict[str, Any]], bool],
    timeout: float = 15.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_msgs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        while time.monotonic() < deadline:
            rem = max(0.2, deadline - time.monotonic())
            fut = pool.submit(ws.receive_json)
            msg = fut.result(timeout=rem)
            TelemetryMessage.model_validate(msg)
            last_msgs.append(msg)
            if len(last_msgs) > 5:
                last_msgs.pop(0)
            if predicate(msg):
                return msg
    raise AssertionError(f"Timed out waiting for WebSocket message; last={last_msgs}")


def test_synthetic_eeg_generator_modes_and_phase_continuity() -> None:
    gen_chunked = SyntheticEEGGenerator(sfreq=200.0, seed=42, intent="calm")
    chunks = [gen_chunked.next_chunk(PACKET_SAMPLES) for _ in range(80)]
    win_chunked = np.hstack(chunks)
    assert win_chunked.shape == (2, WINDOW_SAMPLES)
    assert win_chunked.dtype == np.float32

    gen_single = SyntheticEEGGenerator(sfreq=200.0, seed=42, intent="calm")
    win_single = gen_single.generate_window(WINDOW_SAMPLES)
    np.testing.assert_allclose(win_chunked, win_single, atol=1e-5)

    calm_report = check_artifacts(win_chunked)
    assert calm_report.ok is True
    assert 20.0 <= max(calm_report.p2p_uv) <= 65.0

    gen_effort = SyntheticEEGGenerator(sfreq=200.0, seed=42, intent="effort")
    effort_win = gen_effort.generate_window(WINDOW_SAMPLES)
    assert check_artifacts(effort_win).ok is True

    # Flatline fault must still trip check_artifacts after NB01 int16 quantization.
    gen_chunked.set_state(fault="lead_off_flatline")
    flat_chunk = gen_chunked.next_chunk(PACKET_SAMPLES)
    unpacked_flat = unpack_patient_frame(pack_patient_frame(0, 0, flat_chunk)).samples_uv
    assert check_artifacts(unpacked_flat).flatline is True

    gen_chunked.set_state(fault="lead_off_rail")
    rail_win = gen_chunked.generate_window(WINDOW_SAMPLES)
    rail_rep = check_artifacts(rail_win)
    assert rail_rep.saturated is True
    assert max(rail_rep.p2p_uv) > 650.0

    gen_chunked.set_state(fault="jaw_clench")
    jaw_win = gen_chunked.generate_window(WINDOW_SAMPLES)
    jaw_rep = check_artifacts(jaw_win)
    assert jaw_rep.saturated is True
    assert max(jaw_rep.p2p_uv) > 600.0

    gen_chunked.set_state(fault="blink_burst")
    blink_win = gen_chunked.generate_window(WINDOW_SAMPLES)
    blink_rep = check_artifacts(blink_win)
    assert blink_rep.ok is True
    assert 240.0 <= max(blink_rep.p2p_uv) <= 450.0


def test_sleep_replay_stream_fallback_and_npz(tmp_path: Path) -> None:
    fallback = SleepReplayStream(tmp_path / "missing_replay.npz")
    assert fallback.is_synthetic is True
    assert fallback.n_epochs >= 24

    stages_seen: set[str | None] = set()
    prev_elapsed = 0.0
    for _ in range(fallback.n_epochs):
        win, elapsed, total, stage = fallback.next_window_60x()
        assert win.shape == (2, WINDOW_SAMPLES)
        assert win.dtype == np.float32
        assert check_artifacts(win).ok is True
        assert elapsed - prev_elapsed == pytest.approx(30.0)
        assert total == pytest.approx(fallback.n_epochs * 30.0)
        prev_elapsed = elapsed
        stages_seen.add(stage)
    assert {"Wake", "N1", "N2", "N3", "REM"}.issubset(stages_seen)

    chunk = fallback.next_chunk_realtime(PACKET_SAMPLES)
    assert chunk.shape == (2, PACKET_SAMPLES)
    assert chunk.dtype == np.float32

    # Verify loading a persisted npz archive via save_overnight_replay.
    n_epochs = 4
    n_samples = n_epochs * 30 * SAMPLE_RATE_HZ
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE_HZ
    eeg = np.vstack(
        [20.0 * np.sin(2.0 * np.pi * 10.0 * t), 18.0 * np.cos(2.0 * np.pi * 2.0 * t)]
    ).astype(np.float32)
    labels = np.array([0, 2, 4, -1], dtype=np.int8)
    npz_file = save_overnight_replay(tmp_path / "overnight.npz", eeg, labels, subject_id="SC9999E0")

    loaded = SleepReplayStream(npz_file)
    assert loaded.is_synthetic is False
    assert loaded.subject_id == "SC9999E0"
    assert [loaded.next_window_60x()[3] for _ in range(4)] == ["Wake", "N2", "REM", None]


def test_virtual_beacon_formatter_and_async_udp_sim(tmp_path: Path) -> None:
    cmd = BeaconCommand(
        mode=BeaconMode.CALL_ASSIST,
        confidence=0.94,
        p_asleep=0.12,
        p_asleep_raw=0.10,
        p_call=0.94,
        signal_ok=True,
        montage=("Fp1", "Fp2"),
    )
    plain = format_beacon_status(cmd, use_color=False)
    assert "CALL_ASSIST" in plain
    assert "Fp1/Fp2" in plain
    assert "p_call=0.94" in plain
    colored = format_beacon_status(cmd, use_color=True)
    assert "\033[" in colored

    ingest_port = _free_udp_port()
    beacon_port = _free_udp_port()

    received_frames = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx_sock:
        rx_sock.bind(("127.0.0.1", ingest_port))
        rx_sock.settimeout(1.0)

        async def _stream_patient() -> None:
            patient = VirtualPatientUDP(host="127.0.0.1", port=ingest_port, mode="silent_call")
            await patient.run(duration_sec=0.25, interval_sec=0.05)

        asyncio.run(_stream_patient())
        while True:
            try:
                data, _ = rx_sock.recvfrom(512)
                assert len(data) == PATIENT_FRAME_STRUCT.size
                received_frames.append(unpack_patient_frame(data))
            except socket.timeout:
                break
    assert len(received_frames) >= 2
    assert received_frames[0].samples_uv.shape == (2, PACKET_SAMPLES)

    replay_patient = VirtualPatientUDP(
        host="127.0.0.1",
        port=ingest_port,
        mode="sleep_replay",
        npz_path=tmp_path / "missing.npz",
    )
    assert len(replay_patient.build_packet()) == PATIENT_FRAME_STRUCT.size

    seen_cmds: list[BeaconCommand] = []

    async def _test_beacon() -> None:
        stop_ev = asyncio.Event()

        def _on_cmd(c: BeaconCommand) -> None:
            seen_cmds.append(c)
            stop_ev.set()

        listener = asyncio.create_task(
            run_beacon_listener(
                host="127.0.0.1",
                port=beacon_port,
                use_color=False,
                on_command=_on_cmd,
                stop_event=stop_ev,
            )
        )
        await asyncio.sleep(0.05)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx_sock:
            tx_sock.sendto(cmd.model_dump_json().encode("utf-8"), ("127.0.0.1", beacon_port))
        await asyncio.wait_for(listener, timeout=2.0)

    asyncio.run(_test_beacon())
    assert len(seen_cmds) == 1
    assert seen_cmds[0].mode == BeaconMode.CALL_ASSIST


def test_e2e_live_udp_montage_fault_and_replay(tmp_path: Path) -> None:
    ingest_port = _free_udp_port()
    beacon_port = _free_udp_port()
    catcher = _BeaconUDPCatcher(beacon_port).start()

    app = create_app(
        udp_ingest_port=ingest_port,
        udp_beacon_port=beacon_port,
        load_ubm=True,
        models_dir=tmp_path / "models",
        auto_start_source="live_udp",
    )

    try:
        with TestClient(app) as client:
            health = client.get("/api/health").json()
            assert health["status"] == "ok"
            assert health["model_size"] == "xtiny"
            assert health["source_mode"] == "live_udp"
            assert health["rest_head_loaded"] is False
            assert health["replay_available"] is True
            assert health["calibrated"] is False
            assert health["montage"] == ["Fp1", "Fp2"]

            with client.websocket_connect("/ws/telemetry") as ws:
                gen = SyntheticEEGGenerator(sfreq=float(SAMPLE_RATE_HZ), seed=7, intent="calm")
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                    for seq in range(85):
                        pkt = pack_patient_frame(
                            seq=seq,
                            timestamp_ms=seq * 100,
                            samples_uv=gen.next_chunk(PACKET_SAMPLES),
                        )
                        sender.sendto(pkt, ("127.0.0.1", ingest_port))

                ws_awake = _ws_wait_until(
                    ws,
                    lambda m: m["type"] == "telemetry"
                    and m["beacon"] is not None
                    and m["beacon"]["mode"] == "AWAKE",
                    timeout=15.0,
                )
                assert ws_awake["buffer_fill_ratio"] == 1.0
                assert ws_awake["packet_rate_hz"] > 0.0
                assert ws_awake["inference_ms"] > 0.0
                catcher.wait_for(lambda c: c.mode == BeaconMode.AWAKE, timeout=10.0)

                # Hot-swap montage to O1/O2 and verify MNI305 coordinates update everywhere.
                resp_montage = client.post("/api/montage", json={"channels": ["O1", "O2"]})
                assert resp_montage.status_code == 200
                expected_pos = get_mni305_positions(["O1", "O2"]).tolist()
                np.testing.assert_allclose(resp_montage.json()["mni305_positions"], expected_pos, atol=1e-6)

                health_after = client.get("/api/health").json()
                assert health_after["montage"] == ["O1", "O2"]
                np.testing.assert_allclose(health_after["mni305_positions"], expected_pos, atol=1e-6)

                ws_montage = _ws_wait_until(
                    ws,
                    lambda m: m["type"] == "telemetry"
                    and m["montage"] == ["O1", "O2"]
                    and m["beacon"] is not None
                    and m["beacon"]["montage"] == ["O1", "O2"],
                    timeout=10.0,
                )
                np.testing.assert_allclose(ws_montage["mni305_positions"], expected_pos, atol=1e-6)

                # Inject lead_off_flatline over UDP and verify SIGNAL_LOOSE over WS + Beacon UDP.
                gen.set_state(fault="lead_off_flatline")
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                    for offset in range(15):
                        seq = 85 + offset
                        pkt = pack_patient_frame(
                            seq=seq,
                            timestamp_ms=seq * 100,
                            samples_uv=gen.next_chunk(PACKET_SAMPLES),
                        )
                        sender.sendto(pkt, ("127.0.0.1", ingest_port))

                ws_loose = _ws_wait_until(
                    ws,
                    lambda m: m["type"] == "telemetry"
                    and m["beacon"] is not None
                    and m["beacon"]["mode"] == "SIGNAL_LOOSE",
                    timeout=10.0,
                )
                assert ws_loose["beacon"]["signal_ok"] is False
                assert ws_loose["beacon"]["artifact_reason"] == "flatline"
                catcher.wait_for(lambda c: c.mode == BeaconMode.SIGNAL_LOOSE, timeout=10.0)

                # Switch to 60x overnight Sleep-EDF replay and observe progress + stage labels.
                resp_src = client.post("/api/source", json={"mode": "sleep_replay_60x"})
                assert resp_src.status_code == 200
                assert resp_src.json()["source_mode"] == "sleep_replay_60x"

                r1 = _ws_wait_until(
                    ws,
                    lambda m: m["source_mode"] == "sleep_replay_60x"
                    and m["replay"] is not None
                    and m["replay"]["elapsed_night_sec"] >= 30.0,
                    timeout=10.0,
                )
                r2 = _ws_wait_until(
                    ws,
                    lambda m: m["source_mode"] == "sleep_replay_60x"
                    and m["replay"] is not None
                    and m["replay"]["elapsed_night_sec"] > r1["replay"]["elapsed_night_sec"],
                    timeout=10.0,
                )
                assert r2["replay"]["total_night_sec"] > 0.0
                assert r2["replay"]["ground_truth_stage"] in {"Wake", "N1", "N2", "N3", "REM"}
                assert r2["replay"]["subject_id"]
    finally:
        catcher.close()


def test_e2e_sim_calibration_call_latch_and_acknowledge(tmp_path: Path) -> None:
    ingest_port = _free_udp_port()
    beacon_port = _free_udp_port()
    catcher = _BeaconUDPCatcher(beacon_port).start()

    app = create_app(
        udp_ingest_port=ingest_port,
        udp_beacon_port=beacon_port,
        load_ubm=True,
        models_dir=tmp_path / "models",
        auto_start_source="sim_silent_call",
    )

    try:
        with TestClient(app) as client:
            with client.websocket_connect("/ws/telemetry") as ws:
                _ws_wait_until(
                    ws,
                    lambda m: m["type"] == "telemetry"
                    and m["beacon"] is not None
                    and m["beacon"]["mode"] == "AWAKE",
                    timeout=10.0,
                )

                # Fault injection via /api/sim/state triggers SIGNAL_LOOSE, then recovers.
                assert client.post("/api/sim/state", json={"fault": "lead_off_flatline"}).status_code == 200
                _ws_wait_until(
                    ws,
                    lambda m: m["beacon"] is not None and m["beacon"]["mode"] == "SIGNAL_LOOSE",
                    timeout=10.0,
                )
                catcher.wait_for(lambda c: c.mode == BeaconMode.SIGNAL_LOOSE, timeout=10.0)

                assert client.post("/api/sim/state", json={"intent": "calm", "fault": None}).status_code == 200
                _ws_wait_until(
                    ws,
                    lambda m: m["beacon"] is not None and m["beacon"]["mode"] == "AWAKE",
                    timeout=12.0,
                )

                # Quick 2-phase calibration (phase_sec=4) fits SilentCallHead cleanly.
                cal_start = client.post("/api/calibrate/start", json={"phase_sec": 4})
                assert cal_start.status_code == 200
                assert cal_start.json()["state"] == "calm"

                deadline = time.monotonic() + 20.0
                cal_status: dict[str, Any] = {}
                while time.monotonic() < deadline:
                    cal_status = client.get("/api/calibrate/status").json()
                    if cal_status["state"] == "done":
                        break
                    time.sleep(0.25)

                assert cal_status["state"] == "done"
                assert cal_status["calibrated"] is True
                assert cal_status["n_calm"] >= 2
                assert cal_status["n_effort"] >= 2
                assert cal_status["cv_accuracy"] is not None and cal_status["cv_accuracy"] >= 0.85

                # Switch simulator to sustained effort and verify 2-window CALL_ASSIST latch.
                assert client.post("/api/sim/state", json={"intent": "effort", "fault": None}).status_code == 200
                ws_call = _ws_wait_until(
                    ws,
                    lambda m: m["type"] == "telemetry"
                    and m["beacon"] is not None
                    and m["beacon"]["mode"] == "CALL_ASSIST",
                    timeout=20.0,
                )
                assert ws_call["beacon"]["latch_count"] >= 2
                assert ws_call["beacon"]["p_call"] > 0.80
                catcher.wait_for(lambda c: c.mode == BeaconMode.CALL_ASSIST, timeout=10.0)

                # Acknowledge clears CALL_ASSIST immediately back to AWAKE.
                assert client.post("/api/sim/state", json={"intent": "calm", "fault": None}).status_code == 200
                ack = client.post("/api/call/acknowledge")
                assert ack.status_code == 200
                assert ack.json()["call_active"] is False
                assert ack.json()["latch_count"] == 0

                _ws_wait_until(
                    ws,
                    lambda m: m["beacon"] is not None and m["beacon"]["mode"] == "AWAKE",
                    timeout=10.0,
                )
                catcher.wait_for(lambda c: c.mode == BeaconMode.AWAKE, timeout=10.0)
    finally:
        catcher.close()


def test_dynamic_model_reload_and_static_dashboard_serving(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<html><body>NeuroBeacon UI</body></html>", encoding="utf-8")

    ingest_port = _free_udp_port()
    beacon_port = _free_udp_port()
    app = create_app(
        udp_ingest_port=ingest_port,
        udp_beacon_port=beacon_port,
        load_ubm=False,
        models_dir=models_dir,
        auto_start_source="live_udp",
        dashboard_dist_dir=dist_dir,
    )

    with TestClient(app) as client:
        h0 = client.get("/api/health").json()
        assert h0["rest_head_loaded"] is False
        assert h0["reference_scatter"] is None
        assert h0["benchmark"] is None

        # Static index served at / without shadowing /api/*.
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "NeuroBeacon UI" in root_resp.text

        # Create rest_head_xtiny.joblib and benchmark JSON after startup, verify live reload.
        rng = np.random.default_rng(11)
        X = np.vstack([rng.normal(-1.0, 0.3, (20, 512)), rng.normal(1.0, 0.3, (20, 512))])
        y = np.array([0] * 20 + [1] * 20)
        head = RestHead().fit(X, y)
        proj = BrainStateProjector().fit(X, y, max_points=30)
        head.save(
            models_dir / "rest_head_xtiny.joblib",
            metadata={"representation": "registers", "projector": proj.to_dict()},
        )
        (models_dir / "sleep_edf_benchmark.json").write_text(
            json.dumps({"model_size": "xtiny", "selected_representation": "registers"}),
            encoding="utf-8",
        )

        h1 = client.get("/api/health").json()
        assert h1["rest_head_loaded"] is True
        assert h1["benchmark"]["selected_representation"] == "registers"
        assert len(h1["reference_scatter"]["points"]) == 30
        assert len(h1["reference_scatter"]["labels"]) == 30

        # Check remaining config & calibration control endpoints cleanly.
        assert client.post("/api/notch", json={"notch_hz": 60}).json()["notch_hz"] == 60.0
        assert client.post("/api/notch", json={"notch_hz": 55}).status_code == 400
        assert client.post("/api/montage", json={"channels": ["BAD_CH", "Fp1"]}).status_code == 400
        assert client.post("/api/beacon/target", json={"host": "127.0.0.1", "port": beacon_port}).status_code == 200
        assert client.post("/api/calibrate/abort").json()["state"] == "idle"
        assert client.post("/api/calibrate/reset").json()["calibrated"] is False
