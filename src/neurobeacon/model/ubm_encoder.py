"""Frozen Universal Brain Model encoder wrapper for batched and live EEG inference."""

import time

import numpy as np
import torch
import universal_brain

VALID_REPRESENTATIONS = ("registers", "tokens")


class UBMEncoder:
    """Thin inference wrapper around a frozen Universal Brain Model EEG encoder."""

    def __init__(
        self,
        model_size: str = "xtiny",
        representation: str = "registers",
        device: str | None = None,
    ) -> None:
        if representation not in VALID_REPRESENTATIONS:
            raise ValueError(
                f"representation must be one of {VALID_REPRESENTATIONS}, got {representation!r}"
            )
        self.model_size = model_size
        self.representation = representation
        target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(target_device)

        self.encoder = universal_brain.load_encoder(
            model_size, device="eeg", progress=False
        )
        self.set_representation(representation)
        self.encoder.to(self.device)
        self.encoder.eval()
        self.last_latency_ms: float = 0.0

    def set_representation(self, representation: str) -> None:
        """Switch the underlying UBM encoder output representation mode."""
        if representation not in VALID_REPRESENTATIONS:
            raise ValueError(
                f"representation must be one of {VALID_REPRESENTATIONS}, got {representation!r}"
            )
        self.representation = representation
        self.encoder.representation = representation

    def embed(self, x: np.ndarray, channel_positions: np.ndarray) -> np.ndarray:
        """Compute pooled embeddings of shape (B, D) from (C, N) or (B, C, N) EEG."""
        x_arr = np.asarray(x, dtype=np.float32)
        if x_arr.ndim == 2:
            x_arr = x_arr[np.newaxis, ...]
        elif x_arr.ndim != 3:
            raise ValueError(f"x must have shape (C, N) or (B, C, N), got {x_arr.shape}")

        batch_size, n_channels, _ = x_arr.shape
        pos_arr = np.asarray(channel_positions, dtype=np.float32)
        if pos_arr.ndim == 2:
            pos_arr = np.broadcast_to(pos_arr[np.newaxis, ...], (batch_size, n_channels, 3)).copy()
        elif pos_arr.ndim == 3:
            if pos_arr.shape[0] == 1 and batch_size > 1:
                pos_arr = np.broadcast_to(pos_arr, (batch_size, n_channels, 3)).copy()
            elif pos_arr.shape[0] != batch_size:
                raise ValueError(
                    f"channel_positions batch {pos_arr.shape[0]} != x batch {batch_size}"
                )
        else:
            raise ValueError(
                f"channel_positions must have shape (C, 3) or (B, C, 3), got {pos_arr.shape}"
            )

        if pos_arr.shape[1] != n_channels or pos_arr.shape[2] != 3:
            raise ValueError(
                f"channel_positions must match (B, {n_channels}, 3), got {pos_arr.shape}"
            )

        x_tensor = torch.from_numpy(np.ascontiguousarray(x_arr))
        pos_tensor = torch.from_numpy(np.ascontiguousarray(pos_arr))

        start = time.perf_counter()
        with torch.no_grad():
            tokens = self.encoder(x=x_tensor, channel_positions=pos_tensor)
            if self.representation == "registers":
                pooled = tokens.reshape(tokens.shape[0], -1)
            else:
                pooled = tokens.mean(dim=1)
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        return pooled.detach().cpu().numpy().astype(np.float32)
