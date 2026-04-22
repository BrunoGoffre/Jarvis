"""Herald entry point — python -m herald."""

import asyncio
import signal
import sys

from herald.config import load_config
from herald.orchestrator import Orchestrator
from herald.utils.logging import setup_logging


def main() -> None:
    """Start Herald voice intelligence system."""
    config = load_config()
    setup_logging(config.general.log_level)

    orchestrator = Orchestrator(config)

    # Graceful shutdown on Ctrl+C
    loop = asyncio.new_event_loop()

    def _shutdown(sig: signal.Signals) -> None:
        print("\n[Herald] Shutting down...")
        loop.create_task(orchestrator.shutdown())

    if sys.platform == "win32":
        # Windows doesn't support add_signal_handler
        signal.signal(signal.SIGINT, lambda s, f: _shutdown(s))
    else:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _shutdown, sig)

    try:
        loop.run_until_complete(orchestrator.run())
    except KeyboardInterrupt:
        loop.run_until_complete(orchestrator.shutdown())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
