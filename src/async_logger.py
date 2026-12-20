"""Stage 5: Non-blocking asynchronous CSV logger backed by queue.Queue."""

from __future__ import annotations

import csv
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Tuple, Union

from src.state_estimator import VehicleState

CSV_COLUMNS = [
    "timestamp_s",
    "dt_s",
    "tag_id",
    "x_m",
    "y_m",
    "yaw_rad",
    "v_mps",
    "omega_radps",
    "tracking_valid",
    "latency_ms",
]


class AsyncCSVLogger:
    """Background worker thread that writes localization CSV logs without blocking the vision loop."""

    def __init__(
        self,
        output_dir: Union[str, Path] = "logs",
        filename_prefix: str = "nmpc_localization",
        queue_maxsize: int = 4096,
        flush_interval_rows: int = 50,
        enabled: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.output_dir = Path(output_dir)
        self.filename_prefix = filename_prefix
        self.flush_interval_rows = max(1, int(flush_interval_rows))

        self._queue: queue.Queue[Optional[Tuple[Any, ...]]] = queue.Queue(
            maxsize=int(queue_maxsize)
        )
        self._thread: Optional[threading.Thread] = None
        self.log_path: Optional[Path] = None
        self.rows_written = 0
        self.rows_dropped = 0

    def start(self) -> Optional[Path]:
        """Create output CSV file and launch background writer thread."""
        if not self.enabled:
            return None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = self.output_dir / f"{self.filename_prefix}_{stamp}.csv"

        self._thread = threading.Thread(
            target=self._writer_loop, name="AsyncCSVLoggerThread", daemon=True
        )
        self._thread.start()
        return self.log_path

    def log(self, state: VehicleState, latency_ms: float) -> None:
        """Enqueue a state record without blocking the caller."""
        if not self.enabled or self._thread is None:
            return

        row = (
            f"{state.timestamp_s:.6f}",
            f"{state.dt_s:.6f}",
            state.tag_id,
            f"{state.x_m:.6f}",
            f"{state.y_m:.6f}",
            f"{state.yaw_rad:.6f}",
            f"{state.v_mps:.6f}",
            f"{state.omega_radps:.6f}",
            int(state.tracking_valid),
            f"{latency_ms:.3f}",
        )
        try:
            self._queue.put_nowait(row)
        except queue.Full:
            self.rows_dropped += 1

    def _writer_loop(self) -> None:
        assert self.log_path is not None
        with self.log_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(CSV_COLUMNS)
            fp.flush()

            since_flush = 0
            while True:
                item = self._queue.get()
                if item is None:
                    self._queue.task_done()
                    break
                writer.writerow(item)
                self.rows_written += 1
                since_flush += 1
                self._queue.task_done()

                if since_flush >= self.flush_interval_rows:
                    fp.flush()
                    since_flush = 0
            fp.flush()

    def stop(self) -> None:
        """Flush queued rows and stop the background writer thread cleanly."""
        if not self.enabled or self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=3.0)
        self._thread = None

    def __enter__(self) -> "AsyncCSVLogger":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()
