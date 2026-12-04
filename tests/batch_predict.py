
from ml.interface import detect_anomaly


def batch_detect(signals: list) -> list:
    if not isinstance(signals, list):
        raise TypeError("Signals must be a list")

    results = []

    for index, features in enumerate(signals):
        try:
            result = detect_anomaly(features)

            results.append({
                "sample_id": index + 1,
                "status": "success",
                **result
            })

        except (TypeError, ValueError) as error:
            results.append({
                "sample_id": index + 1,
                "status": "error",
                "error": str(error)
            })

    return results


def summarize_results(results: list) -> dict:
    successful = [
        item for item in results
        if item["status"] == "success"
    ]

    anomalies = sum(
        item["is_anomaly"] for item in successful
    )

    return {
        "total_samples": len(results),
        "successful": len(successful),
        "normal": len(successful) - anomalies,
        "anomalies": anomalies,
        "errors": len(results) - len(successful)
    }


if __name__ == "__main__":
    signals = [
        {
            "signal_power": 0.5,
            "spectral_entropy": 0.7,
            "peak_frequency": 1000,
            "bandwidth": 200,
            "noise_level": 0.1
        },
        {
            "signal_power": 0.95,
            "spectral_entropy": 0.25,
            "peak_frequency": 1900,
            "bandwidth": 550,
            "noise_level": 0.45
        }
    ]

    results = batch_detect(signals)

    for result in results:
        print(result)

    print("Summary:", summarize_results(results))
