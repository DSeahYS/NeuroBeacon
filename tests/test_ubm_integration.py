"""Integration tests using real universal-brain-xtiny encoder and spectral baseline."""

import json
from pathlib import Path

import mne
import numpy as np
import pytest

from neurobeacon.model.heads import RestHead, SilentCallHead
from neurobeacon.model.state_machine import BrainStateProjector, NeuroBeaconStateMachine
from neurobeacon.model.ubm_encoder import UBMEncoder
from neurobeacon.protocol import UV_PER_LSB, BeaconMode
from neurobeacon.signal.montage import get_mni305_positions
from neurobeacon.signal.preprocess import check_artifacts, preprocess_eeg_window
from neurobeacon.training.benchmark_baseline import (
    evaluate_group_cv,
    extract_spectral_features,
)
from neurobeacon.training.sleep_edf import (
    extract_balanced_subject_windows,
    run_sleep_edf_pipeline,
    save_overnight_replay,
)


def _synth_window(freq_hz: float, amp_uv: float = 25.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(1600, dtype=np.float64) / 200.0
    ch0 = amp_uv * np.sin(2 * np.pi * freq_hz * t) + rng.normal(0.0, 2.0, 1600)
    ch1 = amp_uv * np.cos(2 * np.pi * freq_hz * t) + rng.normal(0.0, 2.0, 1600)
    return np.vstack([ch0, ch1]).astype(np.float32)


@pytest.mark.parametrize(
    ("representation", "expected_dim"),
    [("registers", 512), ("tokens", 128)],
)
def test_ubm_encoder_shapes_and_end_to_end(
    representation: str, expected_dim: int
) -> None:
    enc = UBMEncoder(model_size="xtiny", representation=representation, device="cpu")
    pos = get_mni305_positions(("Fp1", "Fp2"))

    raw_single = _synth_window(10.0, seed=1)
    assert check_artifacts(raw_single).ok is True
    pre_single = preprocess_eeg_window(raw_single)
    emb_single = enc.embed(pre_single, pos)
    assert emb_single.shape == (1, expected_dim)
    assert emb_single.dtype == np.float32
    assert np.all(np.isfinite(emb_single))
    assert enc.last_latency_ms > 0.0

    batch = np.stack([pre_single, preprocess_eeg_window(_synth_window(2.0, seed=2))])
    emb_batch = enc.embed(batch, pos)
    assert emb_batch.shape == (2, expected_dim)
    assert np.all(np.isfinite(emb_batch))


def test_end_to_end_pipeline_with_heads_and_state_machine() -> None:
    enc = UBMEncoder(model_size="xtiny", representation="registers", device="cpu")
    pos = get_mni305_positions(("Fp1", "Fp2"))

    wake_wins = [preprocess_eeg_window(_synth_window(10.0, seed=i)) for i in range(6)]
    sleep_wins = [
        preprocess_eeg_window(_synth_window(2.0, seed=100 + i)) for i in range(6)
    ]
    X_wake = enc.embed(np.stack(wake_wins), pos)
    X_sleep = enc.embed(np.stack(sleep_wins), pos)

    X = np.vstack([X_wake, X_sleep])
    y = np.array([0] * 6 + [1] * 6)
    rest_head = RestHead().fit(X, y)
    call_head = SilentCallHead()
    call_head.fit(X_wake, X_sleep)

    sm = NeuroBeaconStateMachine(ema_alpha=1.0)
    raw = _synth_window(2.0, seed=999)
    report = check_artifacts(raw)
    emb = enc.embed(preprocess_eeg_window(raw), pos)
    p_asleep = rest_head.predict_proba_asleep(emb)
    p_call = call_head.predict_proba_call(emb)
    cmd = sm.step(report, p_asleep, p_call, calibrated=call_head.is_calibrated)
    assert cmd.signal_ok is True
    assert cmd.mode in (BeaconMode.PROTECTED_REST, BeaconMode.AWAKE)


def test_spectral_baseline_features_and_group_cv() -> None:
    wake = np.stack(
        [preprocess_eeg_window(_synth_window(10.0, seed=i)) for i in range(12)]
    )
    sleep = np.stack(
        [preprocess_eeg_window(_synth_window(2.0, seed=50 + i)) for i in range(12)]
    )
    windows = np.concatenate([wake, sleep], axis=0)
    y = np.array([0] * 12 + [1] * 12)
    groups = np.array([i % 4 for i in range(12)] + [i % 4 for i in range(12)])

    feats = extract_spectral_features(windows, sfreq=200.0)
    assert feats.shape == (24, 28)
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))

    metrics = evaluate_group_cv(feats, y, groups)
    assert metrics["balanced_accuracy"] > 0.90
    assert metrics["roc_auc"] is not None and metrics["roc_auc"] > 0.90
    assert metrics["n_subjects"] == 4


def test_sleep_edf_window_extraction_and_replay_save(tmp_path: Path) -> None:
    sfreq = 200
    n_epochs = 10
    samples_per_epoch = 30 * sfreq
    total_samples = n_epochs * samples_per_epoch
    t = np.arange(total_samples, dtype=np.float64) / sfreq

    data = np.zeros((2, total_samples), dtype=np.float32)
    epoch_labels = np.array([0, 0, 0, 0, 2, 2, 4, 3, -1, 1], dtype=np.int8)
    for ep, code in enumerate(epoch_labels):
        s0, s1 = ep * samples_per_epoch, (ep + 1) * samples_per_epoch
        freq = 10.0 if code == 0 else 2.0
        data[0, s0:s1] = 25.0 * np.sin(2 * np.pi * freq * t[s0:s1])
        data[1, s0:s1] = 20.0 * np.cos(2 * np.pi * freq * t[s0:s1])
    # Inject saturation artifact into epoch 9 so it gets filtered out.
    data[0, 9 * samples_per_epoch + 2500] = 2000.0

    wins, lbls = extract_balanced_subject_windows(
        data, epoch_labels, max_per_class=2, sfreq=sfreq
    )
    assert wins.shape == (4, 2, 1600)
    assert lbls.tolist() == [0, 0, 1, 1]

    npz_path = save_overnight_replay(
        tmp_path / "replay.npz", data, epoch_labels, subject_id="SC4001E0"
    )
    loaded = np.load(npz_path)
    assert int(loaded["sfreq"]) == 200
    assert str(loaded["subject_id"]) == "SC4001E0"
    assert loaded["eeg_int16"].dtype == np.int16
    assert loaded["eeg_int16"].shape == data.shape
    np.testing.assert_array_equal(loaded["epoch_labels"], epoch_labels)
    np.testing.assert_allclose(
        loaded["eeg_int16"][0, :100] * UV_PER_LSB, data[0, :100], atol=0.1
    )


def _make_synthetic_edf_raw(seed: int) -> tuple[mne.io.RawArray, mne.Annotations]:
    rng = np.random.default_rng(seed)
    sfreq = 100.0
    n_epochs = 24
    samples_per_epoch = int(30.0 * sfreq)
    total_samples = n_epochs * samples_per_epoch
    t = np.arange(total_samples, dtype=np.float64) / sfreq

    # Order intentionally reversed vs SLEEP_EDF_CHANNELS to test reorder_channels.
    sig = np.zeros((3, total_samples), dtype=np.float64)
    ann_onsets: list[float] = []
    ann_durations: list[float] = []
    ann_descs: list[str] = []

    for ep in range(n_epochs):
        s0, s1 = ep * samples_per_epoch, (ep + 1) * samples_per_epoch
        if ep < 8 or ep >= 18:
            desc = "Sleep stage W"
            freq = 10.0
        elif ep < 14:
            desc = "Sleep stage 2"
            freq = 2.0
        elif ep < 17:
            desc = "Sleep stage R"
            freq = 3.0
        else:
            desc = "Sleep stage ?"
            freq = 6.0

        # Volts (25 uV = 25e-6 V).
        sig[0, s0:s1] = 20e-6 * np.cos(2 * np.pi * freq * t[s0:s1]) + rng.normal(0, 1e-6, samples_per_epoch)
        sig[1, s0:s1] = 25e-6 * np.sin(2 * np.pi * freq * t[s0:s1]) + rng.normal(0, 1e-6, samples_per_epoch)
        sig[2, s0:s1] = rng.normal(0, 5e-6, samples_per_epoch)
        ann_onsets.append(ep * 30.0)
        ann_durations.append(30.0)
        ann_descs.append(desc)

    info = mne.create_info(
        ["EEG Pz-Oz", "EEG Fpz-Cz", "EOG horizontal"],
        sfreq=sfreq,
        ch_types=["eeg", "eeg", "eog"],
    )
    raw = mne.io.RawArray(sig, info, verbose=False)
    annotations = mne.Annotations(ann_onsets, ann_durations, ann_descs)
    return raw, annotations


def test_sleep_edf_pipeline_synthetic_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures = {
        "SC4001E0-PSG.edf": _make_synthetic_edf_raw(seed=10),
        "SC4011E0-PSG.edf": _make_synthetic_edf_raw(seed=20),
    }

    def fake_fetch_data(**kwargs):
        return [
            ["SC4001E0-PSG.edf", "SC4001EC-Hypnogram.edf"],
            ["SC4011E0-PSG.edf", "SC4011EC-Hypnogram.edf"],
        ]

    def fake_read_raw_edf(path: str, **kwargs):
        raw, _ = fixtures[Path(path).name]
        return raw.copy()

    def fake_read_annotations(path: str):
        key = Path(path).name.replace("EC-Hypnogram.edf", "E0-PSG.edf")
        _, ann = fixtures[key]
        return ann.copy()

    monkeypatch.setattr(mne.datasets.sleep_physionet.age, "fetch_data", fake_fetch_data)
    monkeypatch.setattr(mne.io, "read_raw_edf", fake_read_raw_edf)
    monkeypatch.setattr(mne, "read_annotations", fake_read_annotations)

    out_dir = tmp_path / "models"
    benchmark = run_sleep_edf_pipeline(
        subjects=2,
        model_size="xtiny",
        raw_dir=tmp_path / "raw",
        output_dir=out_dir,
        device="cpu",
    )

    assert benchmark["n_subjects"] == 2
    assert benchmark["selected_representation"] in ("registers", "tokens")
    assert "ubm_registers" in benchmark
    assert "ubm_tokens" in benchmark
    assert "fft_baseline" in benchmark
    assert "cross_montage_fp1_fp2" in benchmark

    head_path = out_dir / "rest_head_xtiny.joblib"
    bench_path = out_dir / "sleep_edf_benchmark.json"
    replay_path = out_dir / "overnight_replay_subject.npz"
    assert head_path.is_file()
    assert bench_path.is_file()
    assert replay_path.is_file()

    disk_bench = json.loads(bench_path.read_text(encoding="utf-8"))
    assert disk_bench["subjects"] == ["SC4001E0", "SC4011E0"]

    loaded_head, meta = RestHead.load(head_path)
    assert meta["representation"] == benchmark["selected_representation"]
    proj = BrainStateProjector.from_dict(meta["projector"])
    dim = 512 if meta["representation"] == "registers" else 128
    xy = proj.project(np.zeros(dim, dtype=np.float32))
    assert len(xy) == 2
    p = loaded_head.predict_proba_asleep(np.zeros(dim, dtype=np.float32))
    assert 0.0 <= p <= 1.0

    replay = np.load(replay_path)
    assert int(replay["sfreq"]) == 200
    assert replay["eeg_int16"].shape[1] == len(replay["epoch_labels"]) * 6000

