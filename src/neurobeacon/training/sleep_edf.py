"""Sleep-EDF offline training, UBM vs FFT benchmark, and replay artifact builder."""

import argparse
import json
from pathlib import Path
from typing import Any

import mne
import numpy as np

from ..config import SAMPLE_RATE_HZ, WINDOW_SAMPLES
from ..model.heads import RestHead
from ..model.state_machine import BrainStateProjector
from ..model.ubm_encoder import UBMEncoder
from ..protocol import UV_PER_LSB
from ..signal.montage import get_mni305_positions
from ..signal.preprocess import check_artifacts, preprocess_eeg_window
from .benchmark_baseline import evaluate_group_cv, extract_spectral_features

SLEEP_EDF_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]
EPOCH_SEC = 30.0
SAMPLES_PER_EPOCH = int(EPOCH_SEC * SAMPLE_RATE_HZ)
TRIM_MARGIN_SEC = 1800.0
WINDOW_OFFSET_SAMPLES = 11 * SAMPLE_RATE_HZ

STAGE_TO_EPOCH_CODE: dict[str, int] = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}


def _build_epoch_labels(
    annotations: mne.Annotations, trim_start_sec: float, n_epochs: int
) -> np.ndarray:
    labels = np.full(n_epochs, -1, dtype=np.int8)
    for ann in annotations:
        code = STAGE_TO_EPOCH_CODE.get(str(ann["description"]), -1)
        if code < 0:
            continue
        onset = float(ann["onset"])
        duration = float(ann["duration"])
        start_ep = max(0, int(np.floor((onset - trim_start_sec + 1e-6) / EPOCH_SEC)))
        end_ep = min(
            n_epochs, int(np.ceil((onset + duration - trim_start_sec - 1e-6) / EPOCH_SEC))
        )
        if end_ep > start_ep:
            labels[start_ep:end_ep] = code
    return labels


def load_subject_recording(
    psg_path: str | Path, hypnogram_path: str | Path
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load, trim around sleep, resample to 200 Hz, and align 30s epoch labels."""
    raw = mne.io.read_raw_edf(
        str(psg_path), include=SLEEP_EDF_CHANNELS, preload=False, verbose=False
    )
    raw.pick(SLEEP_EDF_CHANNELS)
    raw.reorder_channels(SLEEP_EDF_CHANNELS)

    annotations = mne.read_annotations(str(hypnogram_path))
    raw.set_annotations(annotations, emit_warning=False)

    total_dur_sec = float(raw.n_times / raw.info["sfreq"])
    sleep_intervals = [
        (float(a["onset"]), float(a["onset"]) + float(a["duration"]))
        for a in annotations
        if STAGE_TO_EPOCH_CODE.get(str(a["description"]), -1) > 0
    ]

    if sleep_intervals:
        first_sleep = min(s for s, _ in sleep_intervals)
        last_sleep = max(e for _, e in sleep_intervals)
        trim_start = max(0.0, first_sleep - TRIM_MARGIN_SEC)
        trim_end = min(total_dur_sec, last_sleep + TRIM_MARGIN_SEC)
    else:
        trim_start = 0.0
        trim_end = total_dur_sec

    trim_start = float(int(trim_start // EPOCH_SEC) * EPOCH_SEC)
    n_epochs = max(1, int((trim_end - trim_start) // EPOCH_SEC))
    exact_end = min(total_dur_sec, trim_start + n_epochs * EPOCH_SEC)
    n_epochs = int((exact_end - trim_start) // EPOCH_SEC)
    exact_end = trim_start + n_epochs * EPOCH_SEC

    raw.crop(tmin=trim_start, tmax=exact_end, include_tmax=False, verbose=False)
    raw.load_data(verbose=False)
    if abs(float(raw.info["sfreq"]) - SAMPLE_RATE_HZ) > 1e-3:
        raw.resample(SAMPLE_RATE_HZ, verbose=False)

    # MNE represents EDF EEG channels in Volts; scale to microvolts.
    data_uv = raw.get_data() * 1e6
    usable_epochs = min(n_epochs, data_uv.shape[1] // SAMPLES_PER_EPOCH)
    data_uv = data_uv[:, : usable_epochs * SAMPLES_PER_EPOCH].astype(np.float32)
    epoch_labels = _build_epoch_labels(annotations, trim_start, usable_epochs)
    subject_id = Path(psg_path).stem.replace("-PSG", "")
    return data_uv, epoch_labels, subject_id


def _even_subsample(indices: list[int], max_count: int) -> list[int]:
    if len(indices) <= max_count:
        return indices
    pick = np.linspace(0, len(indices) - 1, max_count, dtype=np.int64)
    return [indices[int(i)] for i in pick]


def extract_balanced_subject_windows(
    data_uv: np.ndarray,
    epoch_labels: np.ndarray,
    max_per_class: int = 120,
    sfreq: float = SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract clean, balanced Wake/Sleep 8s windows spread across one subject night."""
    wake_windows: list[np.ndarray] = []
    sleep_windows: list[np.ndarray] = []

    for epoch_idx, code in enumerate(epoch_labels):
        if code < 0:
            continue
        start = epoch_idx * SAMPLES_PER_EPOCH + WINDOW_OFFSET_SAMPLES
        stop = start + WINDOW_SAMPLES
        if stop > data_uv.shape[1]:
            break
        win_uv = data_uv[:, start:stop]
        if not check_artifacts(win_uv).ok:
            continue
        if code == 0:
            wake_windows.append(win_uv)
        else:
            sleep_windows.append(win_uv)

    chosen_wake = _even_subsample(list(range(len(wake_windows))), max_per_class)
    chosen_sleep = _even_subsample(list(range(len(sleep_windows))), max_per_class)

    windows: list[np.ndarray] = []
    labels: list[int] = []
    for idx in chosen_wake:
        windows.append(preprocess_eeg_window(wake_windows[idx], sfreq=sfreq))
        labels.append(0)
    for idx in chosen_sleep:
        windows.append(preprocess_eeg_window(sleep_windows[idx], sfreq=sfreq))
        labels.append(1)

    if not windows:
        return (
            np.empty((0, 2, WINDOW_SAMPLES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    return np.stack(windows).astype(np.float32), np.asarray(labels, dtype=np.int64)


def save_overnight_replay(
    path: str | Path,
    data_uv: np.ndarray,
    epoch_labels: np.ndarray,
    subject_id: str,
) -> Path:
    """Persist a trimmed 200 Hz recording quantized at 0.1 uV/LSB for replay."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eeg_int16 = np.clip(np.rint(data_uv / UV_PER_LSB), -32768, 32767).astype(np.int16)
    np.savez_compressed(
        out_path,
        eeg_int16=eeg_int16,
        sfreq=np.int32(SAMPLE_RATE_HZ),
        epoch_labels=epoch_labels.astype(np.int8),
        subject_id=np.asarray(subject_id),
    )
    return out_path


def run_sleep_edf_pipeline(
    subjects: int = 8,
    model_size: str = "xtiny",
    raw_dir: str | Path = "data/raw",
    output_dir: str | Path = "models",
    device: str | None = None,
) -> dict[str, Any]:
    """Fetch Sleep-EDF subjects, benchmark UBM vs FFT, and save Phase 1 artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = mne.datasets.sleep_physionet.age.fetch_data(
        subjects=list(range(subjects)),
        recording=[1],
        on_missing="ignore",
        path=str(raw_dir),
    )
    if len(pairs) < 2:
        raise RuntimeError(
            f"Need at least 2 Sleep-EDF subjects for GroupKFold, got {len(pairs)}"
        )

    all_windows: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    subject_ids: list[str] = []
    replay_saved = False

    for subj_idx, (psg_path, hyp_path) in enumerate(pairs):
        data_uv, epoch_labels, subject_id = load_subject_recording(psg_path, hyp_path)
        if not replay_saved:
            save_overnight_replay(
                out_dir / "overnight_replay_subject.npz",
                data_uv=data_uv,
                epoch_labels=epoch_labels,
                subject_id=subject_id,
            )
            replay_saved = True

        win_arr, lbl_arr = extract_balanced_subject_windows(data_uv, epoch_labels)
        if win_arr.shape[0] == 0:
            continue
        all_windows.append(win_arr)
        all_labels.append(lbl_arr)
        all_groups.append(np.full(win_arr.shape[0], subj_idx, dtype=np.int64))
        subject_ids.append(subject_id)

    X_windows = np.concatenate(all_windows, axis=0)
    y = np.concatenate(all_labels, axis=0)
    groups = np.concatenate(all_groups, axis=0)

    pos_fpz_pz = get_mni305_positions(("Fpz", "Pz"))
    pos_fp1_fp2 = get_mni305_positions(("Fp1", "Fp2"))

    encoder = UBMEncoder(model_size=model_size, representation="registers", device=device)
    X_reg = encoder.embed(X_windows, pos_fpz_pz)
    X_reg_fp1_fp2 = encoder.embed(X_windows, pos_fp1_fp2)

    encoder.set_representation("tokens")
    X_tok = encoder.embed(X_windows, pos_fpz_pz)
    X_tok_fp1_fp2 = encoder.embed(X_windows, pos_fp1_fp2)

    X_fft = extract_spectral_features(X_windows, sfreq=SAMPLE_RATE_HZ)

    reg_metrics = evaluate_group_cv(X_reg, y, groups)
    tok_metrics = evaluate_group_cv(X_tok, y, groups)
    fft_metrics = evaluate_group_cv(X_fft, y, groups)

    use_tokens = (
        tok_metrics["balanced_accuracy"] > reg_metrics["balanced_accuracy"] + 0.02
    )
    selected_rep = "tokens" if use_tokens else "registers"
    X_selected = X_tok if use_tokens else X_reg
    X_selected_cross = X_tok_fp1_fp2 if use_tokens else X_reg_fp1_fp2

    cross_montage_metrics = evaluate_group_cv(
        X_selected, y, groups, X_eval=X_selected_cross
    )

    head = RestHead().fit(X_selected, y)
    projector = BrainStateProjector().fit(X_selected, y, max_points=300)

    selected_metrics = tok_metrics if use_tokens else reg_metrics
    benchmark = {
        "model_size": model_size,
        "subjects": subject_ids,
        "n_subjects": len(subject_ids),
        "n_windows": int(len(y)),
        "selected_representation": selected_rep,
        "ubm_registers": reg_metrics,
        "ubm_tokens": tok_metrics,
        "fft_baseline": fft_metrics,
        "cross_montage_fp1_fp2": cross_montage_metrics,
    }

    head.save(
        out_dir / f"rest_head_{model_size}.joblib",
        metadata={
            "model_size": model_size,
            "representation": selected_rep,
            "montage_trained": ("Fpz", "Pz"),
            "n_subjects": len(subject_ids),
            "n_windows": int(len(y)),
            "metrics": selected_metrics,
            "cross_montage_fp1_fp2": cross_montage_metrics,
            "projector": projector.to_dict(),
        },
    )
    (out_dir / "sleep_edf_benchmark.json").write_text(
        json.dumps(benchmark, indent=2), encoding="utf-8"
    )
    return benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train NeuroBeacon RestHead and benchmark UBM vs FFT on Sleep-EDF."
    )
    parser.add_argument("--subjects", type=int, default=8)
    parser.add_argument("--model-size", type=str, default="xtiny")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--output-dir", type=str, default="models")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    result = run_sleep_edf_pipeline(
        subjects=args.subjects,
        model_size=args.model_size,
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        device=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
