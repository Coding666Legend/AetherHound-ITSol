
import json
import statistics
import time
from pathlib import Path

from ml.interface import detect_anomaly
from ml.predict import clear_model_cache


ROOT = Path(__file__).resolve().parents[1]

SAMPLE = {
    "signal_power": 0.5,
    "spectral_entropy": 0.7,
    "peak_frequency": 1000,
    "bandwidth": 200,
    "noise_level": 0.1
}


def benchmark(iterations=100):
    if iterations <= 0:
        raise ValueError(
            "Iterations must be positive"
        )

    clear_model_cache()

    start = time.perf_counter()
    detect_anomaly(SAMPLE)

    cold_start = (
        time.perf_counter() - start
    ) * 1000

    durations = []

    for _ in range(iterations):
        start = time.perf_counter()

        detect_anomaly(SAMPLE)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        durations.append(elapsed)

    total_ms = sum(durations)

    report = {
        "iterations": iterations,
        "cold_start_ms": round(cold_start, 4),
        "average_latency_ms": round(
            statistics.mean(durations), 4
        ),
        "median_latency_ms": round(
            statistics.median(durations), 4
        ),
        "minimum_latency_ms": round(
            min(durations), 4
        ),
        "maximum_latency_ms": round(
            max(durations), 4
        ),
        "predictions_per_second": round(
            iterations / (total_ms / 1000), 2
        )
    }

    output = ROOT / "reports" / "benchmark.json"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output, "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    return report


if __name__ == "__main__":
    print("AETHERHOUND PERFORMANCE BENCHMARK")

    results = benchmark(100)

    for key, value in results.items():
        print(f"{key}: {value}")
