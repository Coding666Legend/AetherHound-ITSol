
import csv
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOG_FILE = ROOT / "logs" / "detections.csv"

FIELDS = [
    "timestamp",
    "sample_id",
    "anomaly_score",
    "threshold",
    "is_anomaly"
]


def log_detection(result, sample_id=1, path=None):
    path = Path(path) if path else LOG_FILE

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    write_header = (
        not path.exists()
        or path.stat().st_size == 0
    )

    row = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "sample_id": sample_id,
        "anomaly_score": result["anomaly_score"],
        "threshold": result["threshold"],
        "is_anomaly": result["is_anomaly"]
    }

    with open(
        path,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        if write_header:
            writer.writeheader()

        writer.writerow(row)

    return path


if __name__ == "__main__":
    sample = {
        "anomaly_score": 126.594,
        "threshold": 1.9697,
        "is_anomaly": True
    }

    print("Log saved:", log_detection(sample))
