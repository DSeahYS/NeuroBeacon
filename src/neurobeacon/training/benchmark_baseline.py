"""Spectral FFT baseline feature extraction and subject-grouped cross-validation."""

from typing import Any

import numpy as np
from scipy import signal
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from ..model.heads import build_logistic_pipeline

SPECTRAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("sigma", 12.0, 16.0),
    ("beta", 16.0, 30.0),
    ("gamma", 30.0, 45.0),
)


def extract_spectral_features(
    windows: np.ndarray, sfreq: float = 200.0
) -> np.ndarray:
    """Extract per-channel log/relative Welch band powers and spectral ratios."""
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    elif arr.ndim != 3:
        raise ValueError(
            f"windows must have shape (N, C, T) or (C, T), got {arr.shape}"
        )

    n_samples_per_win = arr.shape[-1]
    nperseg = min(n_samples_per_win, int(round(sfreq * 2.0)))
    freqs, psd = signal.welch(arr, fs=sfreq, nperseg=nperseg, axis=-1)

    band_powers: list[np.ndarray] = []
    for _, f_low, f_high in SPECTRAL_BANDS:
        mask = (freqs >= f_low) & (freqs <= f_high)
        if np.sum(mask) < 2:
            # Fallback to nearest bins if frequency resolution is coarse.
            idx = np.where(mask)[0]
            power = np.sum(psd[..., idx], axis=-1) * (freqs[1] - freqs[0])
        else:
            power = np.trapezoid(psd[..., mask], freqs[mask], axis=-1)
        band_powers.append(np.maximum(power, 1e-12))

    # Shape: (n_bands, N, C) -> transpose to (N, C, n_bands)
    stacked = np.stack(band_powers, axis=-1)
    total_power = np.maximum(np.sum(stacked, axis=-1, keepdims=True), 1e-12)

    log_abs = np.log(stacked)
    rel_power = stacked / total_power

    delta = stacked[..., 0:1]
    theta = stacked[..., 1:2]
    alpha = stacked[..., 2:3]
    beta = stacked[..., 4:5]

    delta_alpha_ratio = delta / np.maximum(alpha, 1e-8)
    theta_beta_ratio = theta / np.maximum(beta, 1e-8)

    per_channel = np.concatenate(
        [log_abs, rel_power, delta_alpha_ratio, theta_beta_ratio], axis=-1
    )
    return per_channel.reshape(arr.shape[0], -1).astype(np.float32)


def evaluate_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int | None = None,
    X_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run subject-grouped cross-validation and return classification metrics."""
    X_arr = np.asarray(X, dtype=np.float64)
    X_eval_arr = X_arr if X_eval is None else np.asarray(X_eval, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    groups_arr = np.asarray(groups)

    if X_eval_arr.shape != X_arr.shape:
        raise ValueError(
            f"X_eval shape {X_eval_arr.shape} must match X shape {X_arr.shape}"
        )

    unique_groups = np.unique(groups_arr)
    if len(unique_groups) < 2:
        raise ValueError("evaluate_group_cv requires at least 2 distinct groups")

    splits = n_splits if n_splits is not None else min(5, len(unique_groups))
    splits = max(2, min(splits, len(unique_groups)))

    gkf = GroupKFold(n_splits=splits)
    oof_pred = np.empty(y_arr.shape[0], dtype=np.int64)
    oof_prob = np.empty(y_arr.shape[0], dtype=np.float64)

    for train_idx, test_idx in gkf.split(X_arr, y_arr, groups_arr):
        pipe = build_logistic_pipeline()
        pipe.fit(X_arr[train_idx], y_arr[train_idx])
        classes = pipe.named_steps["clf"].classes_
        pos_idx = int(np.where(classes == 1)[0][0])
        oof_pred[test_idx] = pipe.predict(X_eval_arr[test_idx])
        oof_prob[test_idx] = pipe.predict_proba(X_eval_arr[test_idx])[:, pos_idx]

    bal_acc = float(balanced_accuracy_score(y_arr, oof_pred))
    roc_auc = (
        float(roc_auc_score(y_arr, oof_prob)) if len(np.unique(y_arr)) > 1 else None
    )
    wake_recall = float(recall_score(y_arr, oof_pred, pos_label=0, zero_division=0))
    sleep_recall = float(recall_score(y_arr, oof_pred, pos_label=1, zero_division=0))

    return {
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "wake_recall": wake_recall,
        "sleep_recall": sleep_recall,
        "n_samples": int(len(y_arr)),
        "n_subjects": int(len(unique_groups)),
        "n_splits": int(splits),
    }
