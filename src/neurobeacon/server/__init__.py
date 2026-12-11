"""NeuroBeacon FastAPI edge server, replay orchestration, and telemetry schemas."""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CalibrationController": (".app", "CalibrationController"),
    "CalibrationStatus": (".app", "CalibrationStatus"),
    "NeuroBeaconEngine": (".app", "NeuroBeaconEngine"),
    "TelemetryMessage": (".app", "TelemetryMessage"),
    "app": (".app", "app"),
    "create_app": (".app", "create_app"),
    "ReplayEngine": (".replay_engine", "ReplayEngine"),
    "ReplayMetadata": (".replay_engine", "ReplayMetadata"),
    "SourceMode": (".replay_engine", "SourceMode"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(mod_name, __name__)
    return getattr(mod, attr_name)
