# src/utils/log.py
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional


class Logger:
    """Write training metrics to stdout and an append-only CSV file.

    Pass *fields* to fix the column order up front so that train and val rows
    always land in the correct columns (empty string for absent keys).

    Usage::

        logger = Logger(Path("logs/gan_x8"),
                        fields=["train/g_loss", "train/d_loss", "train/g_lr",
                                "val/psnr", "val/ssim"])
        logger.log(1000, {"train/g_loss": 0.42, "train/d_loss": 0.31,
                          "train/g_lr": 1e-4})
        logger.log(5000, {"val/psnr": 24.1, "val/ssim": 0.68})
    """

    def __init__(
        self,
        log_dir: Path,
        filename: str = "train_log.csv",
        fields: Optional[List[str]] = None,
    ) -> None:
        """Create the logger, writing the CSV header immediately.

        Args:
            log_dir:  Directory for the CSV file (created if absent).
            filename: CSV filename inside *log_dir*.
            fields:   Ordered list of metric column names (excluding ``step``).
                      The header ``step, <fields…>`` is written on construction
                      so all rows share the same columns regardless of which
                      keys each log() call supplies.  When omitted the header
                      is deferred to the first log() call (legacy behaviour).
        """
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = log_dir / filename

        if fields is not None:
            self._fieldnames: Optional[List[str]] = ["step"] + list(fields)
        else:
            self._fieldnames = None

        # Write header now if fields are fixed and the file is new
        already_exists = self.csv_path.exists()
        self._headers_written = already_exists
        if self._fieldnames is not None and not already_exists:
            with open(self.csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=self._fieldnames).writeheader()
            self._headers_written = True

    def log(self, step: int, metrics: Dict[str, Any]) -> None:
        """Append one row to the CSV and print it to stdout.

        Args:
            step:    Training iteration number.
            metrics: Dict of metric name → value (floats are formatted to 6 dp).
                     Keys not in *fields* are silently ignored; missing keys are
                     written as empty strings.
        """
        row = {"step": step, **metrics}

        # Stdout: format floats to 6 dp, leave other types as-is
        parts = [
            f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()
        ]
        print(f"[step {step:07d}] " + " | ".join(parts), flush=True)

        if self._fieldnames is not None:
            fieldnames = self._fieldnames
            extra = "ignore"
            restval = ""
        else:
            fieldnames = list(row.keys())
            extra = "raise"
            restval = ""

        write_header = not self._headers_written
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=fieldnames, extrasaction=extra, restval=restval
            )
            if write_header:
                writer.writeheader()
                self._headers_written = True
            writer.writerow(row)
