"""Compare same-model score histograms using total variation distance."""
import argparse
import json
from pathlib import Path


def drift(reference, current, minimum=30):
    if (reference["model_version"], reference["artifact_id"]) != (current["model_version"], current["artifact_id"]):
        raise ValueError("Use a baseline with the same model and artifact ID")
    first, second = reference["score_histogram"], current["score_histogram"]
    if len(first) != 10 or len(second) != 10 or any(type(x) is not int or x < 0 for x in first + second):
        raise ValueError("Histograms must contain ten nonnegative counts")
    n, m = sum(first), sum(second)
    if min(n, m) < minimum:
        return {"status": "insufficient_data", "reference_count": n, "current_count": m}
    return {"status": "compared", "reference_count": n, "current_count": m,
            "total_variation": 0.5 * sum(abs(x / n - y / m) for x, y in zip(first, second))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    snapshots = [json.loads(path.read_text(encoding="utf-8-sig")) for path in (args.reference, args.current)]
    print(json.dumps(drift(*snapshots), indent=2))
