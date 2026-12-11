"""Standalone UDP hallway beacon simulator receiving BeaconCommand JSON."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable

from pydantic import ValidationError

from ..config import UDP_BEACON_PORT
from ..protocol import BeaconCommand, BeaconMode

_ANSI_RESET = "\033[0m"
_MODE_COLORS: dict[BeaconMode, str] = {
    BeaconMode.PROTECTED_REST: "\033[33m",
    BeaconMode.AWAKE: "\033[32m",
    BeaconMode.CALL_ASSIST: "\033[36m",
    BeaconMode.SIGNAL_LOOSE: "\033[31m",
    BeaconMode.CALIBRATING: "\033[35m",
}


def format_beacon_status(cmd: BeaconCommand, use_color: bool = True) -> str:
    """Format a compact single-line status readout for a BeaconCommand."""
    montage_label = "/".join(cmd.montage)
    reason = f" ({cmd.artifact_reason})" if cmd.artifact_reason else ""
    line = (
        f"[{cmd.mode.value:14s}] "
        f"conf={cmd.confidence:.2f} "
        f"p_asleep={cmd.p_asleep:.2f} "
        f"p_call={cmd.p_call:.2f} "
        f"montage={montage_label} "
        f"signal_ok={cmd.signal_ok}{reason}"
    )
    if not use_color:
        return line
    color = _MODE_COLORS.get(cmd.mode, "")
    return f"{color}{line}{_ANSI_RESET}"


class VirtualBeaconProtocol(asyncio.DatagramProtocol):
    """Asyncio datagram protocol decoding BeaconCommand packets."""

    def __init__(
        self,
        use_color: bool = True,
        on_command: Callable[[BeaconCommand], None] | None = None,
    ) -> None:
        self.use_color = use_color
        self.on_command = on_command
        self.last_command: BeaconCommand | None = None

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        try:
            cmd = BeaconCommand.model_validate_json(data.decode("utf-8"))
        except (UnicodeDecodeError, ValidationError):
            return
        self.last_command = cmd
        if self.on_command is not None:
            self.on_command(cmd)
        else:
            print(format_beacon_status(cmd, use_color=self.use_color), flush=True)


async def run_beacon_listener(
    host: str = "0.0.0.0",
    port: int = UDP_BEACON_PORT,
    use_color: bool = True,
    on_command: Callable[[BeaconCommand], None] | None = None,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Listen on UDP `(host, port)` and print formatted BeaconCommand telemetry."""
    loop = asyncio.get_running_loop()
    transport, _ = await loop.create_datagram_endpoint(
        lambda: VirtualBeaconProtocol(use_color=use_color, on_command=on_command),
        local_addr=(host, int(port)),
    )
    try:
        if stop_event is not None:
            await stop_event.wait()
        else:
            await asyncio.Future()
    finally:
        transport.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuroBeacon virtual hallway beacon UDP listener.")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=UDP_BEACON_PORT)
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    try:
        asyncio.run(
            run_beacon_listener(host=args.host, port=args.port, use_color=not args.no_color)
        )
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
