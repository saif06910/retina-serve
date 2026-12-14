# Retina Serve

Retina Serve packages the [Retina Shift](https://github.com/saif06910/retina-shift) retinal classifier as a versioned FastAPI service. It validates uploads, verifies the model artifact, offers opt-in caching, and exposes aggregate metrics for monitoring changes in score distributions. **Research and portfolio project only. Not a medical device and not for clinical use.**

## Headline result

On the local duplicate-heavy CPU benchmark, turning on the cache lowered median repeat-request latency from **5.16 ms to 2.07 ms**. The benchmark checked that every response matched between configurations. [Trial metrics](results/metrics.csv)

## Problem and why it matters

Deploying a model requires a stable input contract, explicit artifact identity, and visibility into runtime behavior. When a client repeats the same image request, reusing its deterministic result can reduce inference work. Measuring first-seen and repeated requests separately shows when that reuse helps.

## Data

The timed workload uses images from the held-out [RetinaMNIST 64 release](https://zenodo.org/records/10519652), sent as PNG bytes. The public demo page built into the service uses a generated geometric image. [Attribution](ATTRIBUTION.md) · [Model card](MODEL_CARD.md)

## Method

The API accepts bounded raw JPEG or PNG bytes. A model manifest records preprocessing size, confidence calibration and the weights checksum. The cache stores responses under keyed in-memory digests, with least-recently-used eviction and capacity zero by default. The benchmark alternates the order of cache-on and cache-off across paired trials, warms both strategies and checks response equality. Its measured request path includes request parsing and response serialization through FastAPI's in-process test client.

## Results table

Each configuration processes 192 requests per trial across 6 paired trials. Cells show the median of the corresponding trial statistics.

| Cache | Repeat median (ms) | Repeat p95 (ms) | First-seen median (ms) | Model executions per trial |
| --- | ---: | ---: | ---: | ---: |
| Off | 5.16 | 6.58 | 5.00 | 192 |
| On | 2.07 | 3.27 | 5.48 | 32 |

[Trial metrics](results/metrics.csv) · [Per-request timings](results/requests.csv)

## Figures

![Median and p95 repeat-request latency plus first-seen latency, with cache on and off.](figures/latency.svg)

The [hosted portfolio demo](https://saif06910.github.io/retina-serve/) replays the [captured model response](results/demo_response.json) for the synthetic sample and shows the benchmark. The local demo below makes live inference requests.

```mermaid
flowchart LR
    A[Bounded JPEG or PNG request] --> B{Opt-in cache hit?}
    B -->|Yes| C[Return versioned response]
    B -->|No| D[Decode and validate]
    D --> E[Run verified TorchScript model]
    E --> C
    E --> F[Update aggregate score histogram]
```

## Limitations

The measurements come from a sequential, in-process workload on one Windows CPU, without networking or throughput pressure. Real traffic may contain fewer exact duplicates. Cached results stay in process memory until eviction or restart, and concurrent misses may execute more than once. Histograms exclude cache hits, reset on process restart and may shift with a changing traffic mix. The drift script compares distributions using total variation distance and does not measure clinical performance.

## How to reproduce

Use Python 3.12. Clone Retina Shift alongside this repository, then download the dataset and train there.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --model ../retina-shift/artifacts --data ../retina-shift/data/retinamnist_64.npz
```

Start the demo with its generated brightness fixture:

```sh
docker build -t retina-serve .
docker run --rm -p 127.0.0.1:8000:8000 -e RETINA_DEMO=1 retina-serve
```

Open [the local demo](http://127.0.0.1:8000). For the real model, run this from the repository root in a POSIX shell:

```sh
docker run --rm -p 127.0.0.1:8000:8000 -e RETINA_MODEL_DIR=/model -v "$(cd ../retina-shift/artifacts && pwd):/model:ro" retina-serve
```

On Windows PowerShell, set `$env:RETINA_MODEL_DIR = "../retina-shift/artifacts"` and run `python -m uvicorn retina_serve:from_environment --factory`. For the fixture, set `$env:RETINA_DEMO = "1"` instead, with the model path cleared.

Capture the live histogram and compare it with a reference made from the same locally loaded artifact:

```sh
curl http://127.0.0.1:8000/metrics -o current.json
python monitor.py results/reference_histogram.json current.json
```

Use a fresh reference after retraining. By default the command reports insufficient data until both histograms have enough observations.
