"""Linear classification heads operating on frozen UBM embeddings."""

import inspect
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_logistic_pipeline() -> Pipeline:
    """Create a standardized balanced logistic regression pipeline."""
    params: dict[str, Any] = {
        "class_weight": "balanced",
        "max_iter": 1000,
        "random_state": 42,
    }
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        params["alpha"] = 1.0
    else:
        params["C"] = 1.0
    return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(**params))])


def _positive_class_index(pipeline: Pipeline, positive_label: int = 1) -> int:
    classes = pipeline.named_steps["clf"].classes_
    matches = np.where(classes == positive_label)[0]
    if matches.size == 0:
        raise ValueError(f"Positive class {positive_label} not found in {classes}")
    return int(matches[0])


def _normalize_single_embedding(emb: np.ndarray) -> np.ndarray:
    arr = np.asarray(emb, dtype=np.float64)
    if arr.ndim == 1:
        return arr[np.newaxis, :]
    if arr.ndim == 2 and arr.shape[0] == 1:
        return arr
    raise ValueError(f"Expected 1D (D,) or 2D (1, D) embedding, got {arr.shape}")


class RestHead:
    """Offline-trained Rest vs. Awake binary classifier on UBM embeddings."""

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self.pipeline: Pipeline = pipeline or build_logistic_pipeline()
        self._is_fitted: bool = pipeline is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RestHead":
        """Fit standardized logistic regression on embeddings X (N, D) and labels y (N,)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Incompatible shapes X={X_arr.shape}, y={y_arr.shape}")
        self.pipeline = build_logistic_pipeline()
        self.pipeline.fit(X_arr, y_arr)
        self._is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict P(Asleep) for a batch of embeddings (N, D)."""
        if not self._is_fitted:
            raise RuntimeError("RestHead must be fitted before calling predict_proba")
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        pos_idx = _positive_class_index(self.pipeline, positive_label=1)
        return self.pipeline.predict_proba(X_arr)[:, pos_idx].astype(np.float64)

    def predict_proba_asleep(self, emb: np.ndarray) -> float:
        """Predict scalar P(Asleep) for a single 1D (D,) or 2D (1, D) embedding."""
        if not self._is_fitted:
            raise RuntimeError(
                "RestHead must be fitted before calling predict_proba_asleep"
            )
        emb_2d = _normalize_single_embedding(emb)
        pos_idx = _positive_class_index(self.pipeline, positive_label=1)
        return float(self.pipeline.predict_proba(emb_2d)[0, pos_idx])

    def save(
        self, path: str | Path, metadata: dict[str, Any] | None = None
    ) -> Path:
        """Persist fitted pipeline and metadata via joblib."""
        if not self._is_fitted:
            raise RuntimeError("Cannot save unfitted RestHead")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pipeline": self.pipeline, "metadata": dict(metadata or {})}
        joblib.dump(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> tuple["RestHead", dict[str, Any]]:
        """Load a persisted RestHead and its metadata dictionary."""
        payload = joblib.load(Path(path))
        head = cls(pipeline=payload["pipeline"])
        metadata = dict(payload.get("metadata", {}))
        return head, metadata


class SilentCallHead:
    """Subject-calibrated Calm vs. Sustained Effort classifier on UBM embeddings."""

    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self._is_calibrated: bool = False
        self._cv_accuracy: float | None = None

    def fit(
        self, calm_embs: np.ndarray, effort_embs: np.ndarray
    ) -> dict[str, Any]:
        """Calibrate Silent Call head on calm (label=0) vs effort (label=1) embeddings."""
        calm = np.atleast_2d(np.asarray(calm_embs, dtype=np.float64))
        effort = np.atleast_2d(np.asarray(effort_embs, dtype=np.float64))
        if calm.shape[0] < 1 or effort.shape[0] < 1:
            raise ValueError("Both calm_embs and effort_embs must be non-empty")
        if calm.shape[1] != effort.shape[1]:
            raise ValueError(
                f"Embedding dim mismatch: calm={calm.shape[1]}, effort={effort.shape[1]}"
            )

        X = np.vstack([calm, effort])
        y = np.concatenate(
            [
                np.zeros(calm.shape[0], dtype=np.int64),
                np.ones(effort.shape[0], dtype=np.int64),
            ]
        )

        cv_acc: float | None = None
        min_class = min(calm.shape[0], effort.shape[0])
        if min_class >= 2:
            n_splits = min(5, min_class)
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            oof_pred = np.empty(y.shape[0], dtype=np.int64)
            for train_idx, test_idx in skf.split(X, y):
                fold_pipe = build_logistic_pipeline()
                fold_pipe.fit(X[train_idx], y[train_idx])
                oof_pred[test_idx] = fold_pipe.predict(X[test_idx])
            cv_acc = float(balanced_accuracy_score(y, oof_pred))

        final_pipe = build_logistic_pipeline()
        final_pipe.fit(X, y)
        self.pipeline = final_pipe
        self._is_calibrated = True
        self._cv_accuracy = cv_acc

        return {
            "calibrated": True,
            "cv_accuracy": cv_acc,
            "cv_balanced_accuracy": cv_acc,
            "n_calm": int(calm.shape[0]),
            "n_effort": int(effort.shape[0]),
        }

    def predict_proba_call(self, emb: np.ndarray) -> float:
        """Predict scalar P(Call Intent) for a single 1D (D,) or 2D (1, D) embedding."""
        if not self._is_calibrated or self.pipeline is None:
            raise RuntimeError("SilentCallHead is not calibrated")
        emb_2d = _normalize_single_embedding(emb)
        pos_idx = _positive_class_index(self.pipeline, positive_label=1)
        return float(self.pipeline.predict_proba(emb_2d)[0, pos_idx])

    def reset(self) -> None:
        """Clear calibration state and fitted weights."""
        self.pipeline = None
        self._is_calibrated = False
        self._cv_accuracy = None

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    @property
    def cv_accuracy(self) -> float | None:
        return self._cv_accuracy
