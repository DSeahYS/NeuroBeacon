"""Tests for NeuroBeaconStateMachine, BrainStateProjector, and linear heads."""

import json
from pathlib import Path

import numpy as np
import pytest

from neurobeacon.model.heads import RestHead, SilentCallHead
from neurobeacon.model.state_machine import BrainStateProjector, NeuroBeaconStateMachine
from neurobeacon.protocol import BeaconMode
from neurobeacon.signal.preprocess import ArtifactReport


def _ok_artifact() -> ArtifactReport:
    return ArtifactReport(
        ok=True,
        reason=None,
        p2p_uv=[40.0, 42.0],
        std_uv=[10.0, 11.0],
        flatline=False,
        saturated=False,
    )


def _bad_artifact(reason: str = "flatline") -> ArtifactReport:
    return ArtifactReport(
        ok=False,
        reason=reason,
        p2p_uv=[0.1, 0.1],
        std_uv=[0.02, 0.02],
        flatline=True,
        saturated=False,
    )


def test_state_machine_rest_hysteresis() -> None:
    sm = NeuroBeaconStateMachine(ema_alpha=0.5)
    ok = _ok_artifact()

    # Initial window sets EMA=0.40 -> AWAKE.
    cmd1 = sm.step(ok, p_asleep_raw=0.40, p_call_raw=None)
    assert cmd1.mode == BeaconMode.AWAKE
    assert np.isclose(cmd1.p_asleep, 0.40)

    # EMA moves to 0.5*0.60 + 0.5*0.40 = 0.50 -> still AWAKE (< 0.55 enter).
    cmd2 = sm.step(ok, p_asleep_raw=0.60, p_call_raw=None)
    assert cmd2.mode == BeaconMode.AWAKE
    assert np.isclose(cmd2.p_asleep, 0.50)

    # EMA moves to 0.5*0.70 + 0.5*0.50 = 0.60 >= 0.55 -> enters PROTECTED_REST.
    cmd3 = sm.step(ok, p_asleep_raw=0.70, p_call_raw=None)
    assert cmd3.mode == BeaconMode.PROTECTED_REST

    # EMA moves to 0.5*0.40 + 0.5*0.60 = 0.50 (between 0.45 and 0.55) -> stays PROTECTED_REST.
    cmd4 = sm.step(ok, p_asleep_raw=0.40, p_call_raw=None)
    assert cmd4.mode == BeaconMode.PROTECTED_REST
    assert np.isclose(cmd4.p_asleep, 0.50)

    # EMA drops to 0.5*0.30 + 0.5*0.50 = 0.40 <= 0.45 -> exits to AWAKE.
    cmd5 = sm.step(ok, p_asleep_raw=0.30, p_call_raw=None)
    assert cmd5.mode == BeaconMode.AWAKE


def test_state_machine_signal_loose_preserves_ema_and_resets_latch() -> None:
    sm = NeuroBeaconStateMachine(ema_alpha=0.5)
    ok = _ok_artifact()
    bad = _bad_artifact()

    # Awake with 1 latch step accumulated.
    sm.step(ok, p_asleep_raw=0.20, p_call_raw=0.85, calibrated=True)
    assert sm.latch_count == 1
    assert np.isclose(sm.p_asleep_ema, 0.20)

    # Signal goes loose -> SIGNAL_LOOSE, latch resets, EMA preserved at 0.20.
    loose_cmd = sm.step(bad, p_asleep_raw=None, p_call_raw=None, calibrated=True)
    assert loose_cmd.mode == BeaconMode.SIGNAL_LOOSE
    assert loose_cmd.signal_ok is False
    assert loose_cmd.artifact_reason == "flatline"
    assert loose_cmd.latch_count == 0
    assert np.isclose(loose_cmd.p_asleep, 0.20)

    # Next clean window only counts as latch 1, not 2.
    rec_cmd = sm.step(ok, p_asleep_raw=0.20, p_call_raw=0.85, calibrated=True)
    assert rec_cmd.mode == BeaconMode.AWAKE
    assert rec_cmd.latch_count == 1


def test_state_machine_gates_silent_call_while_asleep() -> None:
    sm = NeuroBeaconStateMachine(ema_alpha=1.0)
    ok = _ok_artifact()

    for _ in range(4):
        cmd = sm.step(ok, p_asleep_raw=0.90, p_call_raw=0.99, calibrated=True)
        assert cmd.mode == BeaconMode.PROTECTED_REST
        assert cmd.latch_count == 0
        assert cmd.p_call == 0.0


def test_state_machine_call_latch_clear_and_acknowledge() -> None:
    sm = NeuroBeaconStateMachine(ema_alpha=1.0)
    ok = _ok_artifact()

    # Boundary 0.80 must NOT increment latch (> 0.80 required).
    c0 = sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.80, calibrated=True)
    assert c0.mode == BeaconMode.AWAKE
    assert c0.latch_count == 0

    # One window > 0.80 followed by dip -> resets latch.
    c1 = sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.85, calibrated=True)
    assert c1.mode == BeaconMode.AWAKE
    assert c1.latch_count == 1
    c2 = sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.60, calibrated=True)
    assert c2.mode == BeaconMode.AWAKE
    assert c2.latch_count == 0

    # Two consecutive > 0.80 -> CALL_ASSIST.
    sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.85, calibrated=True)
    c_trig = sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.92, calibrated=True)
    assert c_trig.mode == BeaconMode.CALL_ASSIST
    assert c_trig.latch_count == 2

    # Stays active between 0.50 and 0.80.
    c_hold = sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.65, calibrated=True)
    assert c_hold.mode == BeaconMode.CALL_ASSIST

    # Clears when dropping below 0.50.
    c_clear = sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.40, calibrated=True)
    assert c_clear.mode == BeaconMode.AWAKE
    assert c_clear.latch_count == 0

    # Re-trigger and test acknowledge_call().
    sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.88, calibrated=True)
    sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.88, calibrated=True)
    assert sm.call_active is True
    sm.acknowledge_call()
    assert sm.call_active is False
    assert sm.latch_count == 0

    # Calibrating overrides to CALIBRATING and resets latch.
    c_cal = sm.step(ok, p_asleep_raw=0.10, p_call_raw=0.95, calibrated=False, calibrating=True)
    assert c_cal.mode == BeaconMode.CALIBRATING
    assert c_cal.latch_count == 0


def test_brain_state_projector_roundtrip() -> None:
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(-1.0, 0.3, (200, 16)), rng.normal(1.0, 0.3, (200, 16))])
    y = np.array([0] * 200 + [1] * 200)

    proj = BrainStateProjector().fit(X, y, max_points=300)
    assert len(proj.ref_points) == 300
    assert len(proj.ref_labels) == 300

    payload = json.loads(json.dumps(proj.to_dict()))
    restored = BrainStateProjector.from_dict(payload)
    xy_orig = proj.project(X[0])
    xy_rest = restored.project(X[0].reshape(1, -1))
    np.testing.assert_allclose(xy_orig, xy_rest, atol=1e-6)


def test_rest_and_silent_call_heads(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    X_wake = rng.normal(-1.5, 0.4, (30, 32))
    X_sleep = rng.normal(1.5, 0.4, (30, 32))
    X = np.vstack([X_wake, X_sleep])
    y = np.array([0] * 30 + [1] * 30)

    rest = RestHead().fit(X, y)
    assert rest.predict_proba_asleep(X_sleep[0]) > 0.8
    assert rest.predict_proba_asleep(X_wake[0].reshape(1, -1)) < 0.2

    model_path = tmp_path / "rest_head.joblib"
    rest.save(model_path, metadata={"representation": "registers", "score": 0.99})
    loaded_head, meta = RestHead.load(model_path)
    assert meta["representation"] == "registers"
    assert np.isclose(
        loaded_head.predict_proba_asleep(X_sleep[0]),
        rest.predict_proba_asleep(X_sleep[0]),
    )

    call_head = SilentCallHead()
    assert call_head.is_calibrated is False
    with pytest.raises(RuntimeError):
        call_head.predict_proba_call(X_wake[0])

    metrics = call_head.fit(X_wake, X_sleep)
    assert call_head.is_calibrated is True
    assert call_head.cv_accuracy is not None and call_head.cv_accuracy > 0.9
    assert metrics["n_calm"] == 30 and metrics["n_effort"] == 30
    assert call_head.predict_proba_call(X_sleep[0]) > 0.8
    assert call_head.predict_proba_call(X_wake[0]) < 0.2

    call_head.reset()
    assert call_head.is_calibrated is False
    assert call_head.cv_accuracy is None
