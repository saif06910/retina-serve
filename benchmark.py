"""Compare cache-off and cache-on on identical, ordered requests."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import random
import statistics
from time import perf_counter_ns

from fastapi.testclient import TestClient
from PIL import Image

from retina_serve import TorchModel, create_app, demo_image


def main():
    import numpy as np

    cli = argparse.ArgumentParser()
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("results"))
    args = cli.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        cases = []
        for image in data["test_images"][:32]:
            buffer = BytesIO()
            Image.fromarray(image).save(buffer, "PNG")
            cases.append(buffer.getvalue())
    if len(set(cases)) != 32:
        raise ValueError("Benchmark requires 32 distinct images")
    model = TorchModel(args.model)
    rng = random.Random(2026)
    workload = [(index, False) for index in range(32)]
    workload.extend((rng.randrange(32), True) for _ in range(160))
    rows, summaries = [], []
    args.out.mkdir(parents=True, exist_ok=True)
    for trial in range(6):
        strategies = ("off", "on") if trial % 2 == 0 else ("on", "off")
        outcomes = {}
        for strategy in strategies:
            timings = []
            with TestClient(create_app(model, 64 if strategy == "on" else 0)) as client:
                def post(data):
                    response = client.post("/v1/predict", content=data, headers={"Content-Type": "image/png"})
                    response.raise_for_status()
                    return response

                # Warm the model and TestClient using a separate image outside the timed workload.
                for _ in range(5):
                    post(demo_image())
                warm = client.get("/metrics").json()
                answers = []
                for index, repeat in workload:
                    start = perf_counter_ns()
                    answer = post(cases[index])
                    elapsed = (perf_counter_ns() - start) / 1_000_000
                    answers.append(answer.json())
                    timings.append(elapsed)
                    rows.append({"trial": trial, "cache": strategy, "case_index": index,
                                 "repeated": int(repeat), "latency_ms": elapsed})
                snapshot = client.get("/metrics").json()
                summaries.append({"trial": trial, "cache": strategy,
                                  "repeat_median_ms": statistics.median(timings[32:]),
                                  "repeat_p95_ms": float(np.quantile(timings[32:], 0.95)),
                                  "cold_median_ms": statistics.median(timings[:32]),
                                  "requests": len(timings),
                                  "model_calls": snapshot["counts"]["inferences"] - warm["counts"]["inferences"],
                                  "artifact_id": model.artifact_id})
                outcomes[strategy] = answers
                if trial == 0 and strategy == "on":
                    histogram = [x - y for x, y in zip(snapshot["score_histogram"], warm["score_histogram"])]
                    (args.out / "reference_histogram.json").write_text(
                        json.dumps({"model_version": model.version, "artifact_id": model.artifact_id,
                                    "score_histogram": histogram}, indent=2) + "\n", encoding="utf-8")
        if outcomes["off"] != outcomes["on"]:
            raise RuntimeError("Cache changed prediction output")
    for name, data in (("requests", rows), ("metrics", summaries)):
        with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, list(data[0]))
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
