# src/utils/log.py
import csv
from pathlib import Path
from typing import Any, Dict


class Logger:
    """Write training metrics to stdout and an append-only CSV file.

    Usage::

        logger = Logger(Path("logs/gan_x8"))
        logger.log(1000, {"train/g_loss": 0.42, "train/d_loss": 0.31})
        logger.log(5000, {"val/psnr": 24.1, "val/ssim": 0.68})
    """

    def __init__(self, log_dir: Path, filename: str = "train_log.csv") -> None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = log_dir / filename
        # If the CSV already exists (resumed run), don't re-write the header
        self._headers_written = self.csv_path.exists()

    def log(self, step: int, metrics: Dict[str, Any]) -> None:
        """Log *metrics* at training *step*.

        Prints a human-readable line to stdout and appends a row to the CSV.
        The CSV header is written once; on resume the existing file is appended to.
        """
        row = {"step": step, **metrics}

        # Stdout: format floats to 6 dp, leave other types as-is
        parts = [
            f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()
        ]
        print(f"[step {step:07d}] " + " | ".join(parts), flush=True)

        write_header = not self._headers_written
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._headers_written = True
            writer.writerow(row)
