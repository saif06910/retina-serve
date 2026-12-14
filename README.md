# Retina Serve

FastAPI wrapper for the [Retina Shift](https://github.com/saif06910/retina-shift) classifier. Send a JPEG or PNG to `POST /v1/predict` and get a score, a deferral flag, and the exact model version. [Try the recorded demo](https://saif06910.github.io/retina-serve/).

## What the cache changed

On the local duplicate-heavy CPU benchmark, turning on the cache lowered median repeat-request latency from **5.16 ms to 2.07 ms**. The benchmark checked that every response matched between configurations. [Trial metrics](results/metrics.csv)

## When it helps

An exact repeat can reuse a prediction. The first request still has to decode and score the image, so the benchmark times first-seen and repeated requests separately.

## Data

The timed workload uses images from the held-out [RetinaMNIST 64 release](https://zenodo.org/records/10519652), sent as PNG bytes. The public demo page built into the service uses a generated geometric image. [Attribution](ATTRIBUTION.md) · [Model card](MODEL_CARD.md)

## Follow a request in the code

1. Start at `create_app()` in [`retina_serve.py`](retina_serve.py). It limits the bytes read from the request and sends the CPU work to a thread.
2. `Service.predict()` checks an optional in-memory cache. On a miss, `decode()` opens the image and `TorchModel.score()` runs the classifier. The service updates its score histogram when inference runs.
3. [`benchmark.py`](benchmark.py) sends identical requests to both configurations and compares every response. [`monitor.py`](monitor.py) compares saved histograms for the same model artifact.

## Results table

Each configuration processes 192 requests per trial across 6 paired trials. Cells show the median of the corresponding trial statistics.

| Cache | Repeat median (ms) | Repeat p95 (ms) | First-seen median (ms) | Model executions per trial |
| --- | ---: | ---: | ---: | ---: |
| Off | 5.16 | 6.58 | 5.00 | 192 |
| On | 2.07 | 3.27 | 5.48 | 32 |

[Trial metrics](results/metrics.csv) · [Per-request timings](results/requests.csv)

## Timing by trial

![Paired median repeat-request latency with and without caching in each of the six trials.](figures/latency.svg)

The hosted page replays a [captured response](results/demo_response.json) from the trained model on the synthetic demo image. The local service makes live requests.

## Limitations

These timings come from one Windows CPU and sequential in-process requests. In real traffic, cache gains depend on how often identical images arrive. Score histograms exclude cache hits and reset when the process restarts. **Research and portfolio project only. Not a medical device and not for clinical use.**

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
