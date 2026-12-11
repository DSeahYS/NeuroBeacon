"""2D brain-state projection and clinical hysteresis state machine."""

from typing import Any

import numpy as np
from sklearn.decomposition import PCA

from ..config import (
    CALL_CLEAR_THRESHOLD,
    CALL_LATCH_WINDOWS,
    CALL_THRESHOLD,
    EMA_ALPHA,
    REST_ENTER_THRESHOLD,
    REST_EXIT_THRESHOLD,
)
from ..protocol import BeaconCommand, BeaconMode
from ..signal.preprocess import ArtifactReport


def _subsample_indices(y: np.ndarray, max_points: int) -> np.ndarray:
    total = len(y)
    if total <= max_points:
        return np.arange(total, dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) <= 1:
        return np.linspace(0, total - 1, max_points, dtype=np.int64)

    selected: list[np.ndarray] = []
    remaining = max_points
    for idx, cls in enumerate(classes):
        cls_indices = np.where(y == cls)[0]
        if idx == len(classes) - 1:
            quota = remaining
        else:
            quota = max(1, int(round(max_points * (counts[idx] / total))))
            quota = min(quota, remaining - (len(classes) - idx - 1))
        take = min(quota, len(cls_indices))
        pick = np.linspace(0, len(cls_indices) - 1, take, dtype=np.int64)
        selected.append(cls_indices[pick])
        remaining -= take
    return np.sort(np.concatenate(selected))


class BrainStateProjector:
    """Lightweight 2D PCA projector with reference points for dashboard visualization."""

    def __init__(self) -> None:
        self.pca = PCA(n_components=2, random_state=42)
        self.ref_points: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.ref_labels: list[int] = []
        self._is_fitted: bool = False

    def fit(
        self, X: np.ndarray, y: np.ndarray, max_points: int = 300
    ) -> "BrainStateProjector":
        """Fit 2D PCA on embeddings X and store up to `max_points` reference points."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2 or X_arr.shape[0] < 2 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(f"Invalid inputs for PCA fit: X={X_arr.shape}, y={y_arr.shape}")

        self.pca = PCA(n_components=2, random_state=42)
        self.pca.fit(X_arr)
        keep_idx = _subsample_indices(y_arr, max_points=max_points)
        self.ref_points = self.pca.transform(X_arr[keep_idx]).astype(np.float32)
        self.ref_labels = [int(v) for v in y_arr[keep_idx]]
        self._is_fitted = True
        return self

    def project(self, emb: np.ndarray) -> tuple[float, float]:
        """Project a single 1D (D,) or 2D (1, D) embedding onto 2D PCA space."""
        if not self._is_fitted:
            raise RuntimeError("BrainStateProjector must be fitted before projecting")
        arr = np.asarray(emb, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        elif arr.ndim != 2 or arr.shape[0] != 1:
            raise ValueError(f"Expected (D,) or (1, D) embedding, got {arr.shape}")
        xy = self.pca.transform(arr)
        return float(xy[0, 0]), float(xy[0, 1])

    def to_dict(self) -> dict[str, Any]:
        """Serialize PCA parameters and reference points into a JSON-safe dict."""
        if not self._is_fitted:
            raise RuntimeError("Cannot serialize unfitted BrainStateProjector")
        return {
            "components": self.pca.components_.tolist(),
            "mean": self.pca.mean_.tolist(),
            "explained_variance": self.pca.explained_variance_.tolist(),
            "explained_variance_ratio": self.pca.explained_variance_ratio_.tolist(),
            "singular_values": self.pca.singular_values_.tolist(),
            "n_components": int(self.pca.n_components_),
            "n_features_in": int(self.pca.n_features_in_),
            "n_samples": int(self.pca.n_samples_),
            "ref_points": self.ref_points.tolist(),
            "ref_labels": list(self.ref_labels),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BrainStateProjector":
        """Reconstruct a BrainStateProjector from a serialized dict."""
        projector = cls()
        pca = PCA(n_components=int(data["n_components"]), random_state=42)
        pca.components_ = np.asarray(data["components"], dtype=np.float64)
        pca.mean_ = np.asarray(data["mean"], dtype=np.float64)
        pca.explained_variance_ = np.asarray(data["explained_variance"], dtype=np.float64)
        pca.explained_variance_ratio_ = np.asarray(
            data["explained_variance_ratio"], dtype=np.float64
        )
        pca.singular_values_ = np.asarray(data["singular_values"], dtype=np.float64)
        pca.n_components_ = int(data["n_components"])
        pca.n_features_in_ = int(data["n_features_in"])
        pca.n_samples_ = int(data["n_samples"])
        projector.pca = pca
        projector.ref_points = np.asarray(data["ref_points"], dtype=np.float32)
        projector.ref_labels = [int(v) for v in data["ref_labels"]]
        projector._is_fitted = True
        return projector


class NeuroBeaconStateMachine:
    """Dual-head clinical state machine with EMA smoothing, hysteresis, and call latch."""

    def __init__(
        self,
        ema_alpha: float = EMA_ALPHA,
        rest_enter_threshold: float = REST_ENTER_THRESHOLD,
        rest_exit_threshold: float = REST_EXIT_THRESHOLD,
        call_threshold: float = CALL_THRESHOLD,
        call_clear_threshold: float = CALL_CLEAR_THRESHOLD,
        call_latch_windows: int = CALL_LATCH_WINDOWS,
        montage: tuple[str, str] = ("Fp1", "Fp2"),
    ) -> None:
        self.ema_alpha = float(ema_alpha)
        self.rest_enter_threshold = float(rest_enter_threshold)
        self.rest_exit_threshold = float(rest_exit_threshold)
        self.call_threshold = float(call_threshold)
        self.call_clear_threshold = float(call_clear_threshold)
        self.call_latch_windows = int(call_latch_windows)
        self.montage = tuple(montage)

        self._p_asleep_ema: float | None = None
        self._is_asleep: bool = False
        self._latch_count: int = 0
        self._call_active: bool = False

    def acknowledge_call(self) -> None:
        """Clear an active Silent Call alert and reset the confirmation latch."""
        self._call_active = False
        self._latch_count = 0

    def reset(self) -> None:
        """Reset EMA, sleep hysteresis, and call latch state."""
        self._p_asleep_ema = None
        self._is_asleep = False
        self._latch_count = 0
        self._call_active = False

    def _update_asleep_ema(self, p_asleep_raw: float | None) -> tuple[float, float]:
        if p_asleep_raw is None:
            ema_val = self._p_asleep_ema if self._p_asleep_ema is not None else 0.0
            return ema_val, ema_val

        raw = float(np.clip(p_asleep_raw, 0.0, 1.0))
        if self._p_asleep_ema is None:
            self._p_asleep_ema = raw
        else:
            self._p_asleep_ema = (
                self.ema_alpha * raw + (1.0 - self.ema_alpha) * self._p_asleep_ema
            )

        if not self._is_asleep and self._p_asleep_ema >= self.rest_enter_threshold:
            self._is_asleep = True
        elif self._is_asleep and self._p_asleep_ema <= self.rest_exit_threshold:
            self._is_asleep = False

        return self._p_asleep_ema, raw

    def _update_call_latch(self, p_call_raw: float | None, calibrated: bool) -> float:
        if not calibrated or p_call_raw is None:
            self._latch_count = 0
            self._call_active = False
            return 0.0

        p_call = float(np.clip(p_call_raw, 0.0, 1.0))
        if self._call_active:
            if p_call < self.call_clear_threshold:
                self._call_active = False
                self._latch_count = 0
            return p_call

        if p_call > self.call_threshold:
            self._latch_count += 1
            if self._latch_count >= self.call_latch_windows:
                self._call_active = True
        else:
            self._latch_count = 0
        return p_call

    def step(
        self,
        artifact: ArtifactReport,
        p_asleep_raw: float | None,
        p_call_raw: float | None,
        calibrated: bool = False,
        calibrating: bool = False,
        seq: int = 0,
        ts_ms: int = 0,
    ) -> BeaconCommand:
        """Advance the state machine by one sliding window and emit a BeaconCommand."""
        if not artifact.ok:
            # Preserve rest EMA across transient electrode/motion artifacts,
            # while resetting the call latch so noise cannot bridge into a trigger.
            self._latch_count = 0
            self._call_active = False
            return BeaconCommand(
                mode=BeaconMode.SIGNAL_LOOSE,
                confidence=0.0,
                p_asleep=self._p_asleep_ema if self._p_asleep_ema is not None else 0.0,
                p_asleep_raw=float(p_asleep_raw) if p_asleep_raw is not None else 0.0,
                p_call=0.0,
                signal_ok=False,
                artifact_reason=artifact.reason,
                montage=self.montage,
                latch_count=0,
                calibrated=calibrated,
                seq=seq,
                ts_ms=ts_ms,
            )

        p_asleep_ema, raw_asleep = self._update_asleep_ema(p_asleep_raw)

        if calibrating:
            self._latch_count = 0
            self._call_active = False
            p_call = float(np.clip(p_call_raw, 0.0, 1.0)) if p_call_raw is not None else 0.0
            return BeaconCommand(
                mode=BeaconMode.CALIBRATING,
                confidence=1.0,
                p_asleep=p_asleep_ema,
                p_asleep_raw=raw_asleep,
                p_call=p_call,
                signal_ok=True,
                artifact_reason=None,
                montage=self.montage,
                latch_count=0,
                calibrated=calibrated,
                seq=seq,
                ts_ms=ts_ms,
            )

        if self._is_asleep:
            self._latch_count = 0
            self._call_active = False
            return BeaconCommand(
                mode=BeaconMode.PROTECTED_REST,
                confidence=p_asleep_ema,
                p_asleep=p_asleep_ema,
                p_asleep_raw=raw_asleep,
                p_call=0.0,
                signal_ok=True,
                artifact_reason=None,
                montage=self.montage,
                latch_count=0,
                calibrated=calibrated,
                seq=seq,
                ts_ms=ts_ms,
            )

        p_call = self._update_call_latch(p_call_raw, calibrated=calibrated)
        if self._call_active:
            mode = BeaconMode.CALL_ASSIST
            confidence = p_call
        else:
            mode = BeaconMode.AWAKE
            confidence = 1.0 - p_asleep_ema

        return BeaconCommand(
            mode=mode,
            confidence=confidence,
            p_asleep=p_asleep_ema,
            p_asleep_raw=raw_asleep,
            p_call=p_call,
            signal_ok=True,
            artifact_reason=None,
            montage=self.montage,
            latch_count=self._latch_count,
            calibrated=calibrated,
            seq=seq,
            ts_ms=ts_ms,
        )

    @property
    def p_asleep_ema(self) -> float | None:
        return self._p_asleep_ema

    @property
    def is_asleep(self) -> bool:
        return self._is_asleep

    @property
    def latch_count(self) -> int:
        return self._latch_count

    @property
    def call_active(self) -> bool:
        return self._call_active
