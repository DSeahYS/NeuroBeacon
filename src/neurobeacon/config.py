"""Runtime configuration and protocol/signal constants for NeuroBeacon."""

from pydantic import BaseModel

SAMPLE_RATE_HZ = 200
WINDOW_SEC = 8.0
WINDOW_SAMPLES = 1600
PACKET_SAMPLES = 20

UDP_INGEST_PORT = 5005
UDP_BEACON_PORT = 5006
API_PORT = 8000

EMA_ALPHA = 0.0645
REST_ENTER_THRESHOLD = 0.55
REST_EXIT_THRESHOLD = 0.45

CALL_THRESHOLD = 0.80
CALL_CLEAR_THRESHOLD = 0.50
CALL_LATCH_WINDOWS = 2


class RuntimeConfig(BaseModel):
    """Mutable runtime settings for signal conditioning, montage, and beacon output."""

    model_size: str = "xtiny"
    notch_hz: float = 50.0
    apply_both_notches: bool = False
    montage: tuple[str, str] = ("Fp1", "Fp2")
    beacon_host: str = "127.0.0.1"
    beacon_port: int = UDP_BEACON_PORT
