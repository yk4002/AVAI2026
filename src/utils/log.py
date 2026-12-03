import csv
from pathlib import Path
from typing import Any, Dict, List, Optional


# Write training metrics to stdout and an append-only CSV file.
class Logger:

    # fields = ordered metric column names (excluding "step"). If given, the
    # "step, <fields...>" header is written now so every row shares the same
    # columns; if omitted, the header is deferred to the first log() call.
    def __init__(
        self,
        log_dir: Path,
        filename: str = "train_log.csv",
        fields: Optional[List[str]] = None,
    ) -> None:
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

    # Append one row to the CSV and print it to stdout. Floats print to 6 dp;
    # keys not in *fields* are ignored, missing keys written as empty strings.
    def log(self, step: int, metrics: Dict[str, Any]) -> None:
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
