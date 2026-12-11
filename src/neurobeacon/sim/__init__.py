"""Virtual patient EEG simulator, Sleep-EDF replay source, and beacon listener."""

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "STAGE_NAMES": (".virtual_patient", "STAGE_NAMES"),
    "SleepReplayStream": (".virtual_patient", "SleepReplayStream"),
    "SyntheticEEGGenerator": (".virtual_patient", "SyntheticEEGGenerator"),
    "VALID_FAULTS": (".virtual_patient", "VALID_FAULTS"),
    "VALID_INTENTS": (".virtual_patient", "VALID_INTENTS"),
    "VirtualPatientUDP": (".virtual_patient", "VirtualPatientUDP"),
    "VirtualBeaconProtocol": (".virtual_beacon", "VirtualBeaconProtocol"),
    "format_beacon_status": (".virtual_beacon", "format_beacon_status"),
    "run_beacon_listener": (".virtual_beacon", "run_beacon_listener"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = import_module(mod_name, __name__)
    return getattr(mod, attr_name)
