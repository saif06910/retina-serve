"""Versioned retinal research inference with bounded input and aggregate monitoring."""
from collections import Counter, OrderedDict
from hashlib import sha256
import hmac
from io import BytesIO
import json
import math
import os
from pathlib import Path
import secrets
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageDraw, ImageOps, ImageStat, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

NOTICE = "Research and portfolio project only. Not a medical device and not for clinical use."
MAX_BYTES = 4 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
BINS = 10


class Prediction(BaseModel):
    model_version: str
    artifact_id: str
    score: float
    deferred: bool
    notice: str = NOTICE


class Fixture:
    version = "fixture-brightness-v1"
    artifact_id = "demo"
    threshold = 0.65

    def score(self, image):
        return ImageStat.Stat(image.convert("L")).mean[0] / 255


class TorchModel:
    """Load a local artifact and use the calibration recorded at training time."""
    def __init__(self, directory):
        import torch

        self.torch = torch
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        spec = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        if spec["input_size"] != 64 or spec["smoke"] or not isinstance(spec["version"], str):
            raise ValueError("Incompatible model manifest")
        self.version = spec["version"]
        self.temperature = float(spec["temperature"])
        self.threshold = float(spec["threshold"])
        if not 0.5 <= self.threshold <= 1 or not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid temperature or deferral threshold")
        payload = (directory / "classifier.pt").read_bytes()
        file_hash = sha256(payload).hexdigest()
        if file_hash != spec["weights_sha256"]:
            raise ValueError("Model checksum mismatch")
        identity = [self.version, file_hash, self.temperature, self.threshold, spec["input_size"]]
        self.artifact_id = sha256(json.dumps(identity).encode()).hexdigest()
        self.model = torch.jit.load(BytesIO(payload), map_location="cpu").eval()

    def score(self, image):
        import numpy as np

        pixels = np.array(image.resize((64, 64), Image.Resampling.BILINEAR))
        inputs = self.torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float().div(255)
        with self.torch.inference_mode():
            return float(self.torch.sigmoid(self.model(inputs) / self.temperature).item())


def decode(payload):
    try:
        with Image.open(BytesIO(payload), formats=["PNG", "JPEG"]) as image:
            if (image.width * image.height > MAX_PIXELS or min(image.size) < 16 or
                    getattr(image, "n_frames", 1) != 1):
                raise ValueError("Unsupported dimensions or frame count")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as error:
        raise HTTPException(422, "Send one valid JPEG or PNG with supported dimensions") from error


class Service:
    """Serve scores and keep a bounded cache and process-local inference counts."""
    def __init__(self, model, capacity=0):
        if not 0 <= capacity <= 1024:
            raise ValueError("Cache capacity must be between 0 and 1024")
        self.model, self.capacity = model, capacity
        self.key = secrets.token_bytes(32)
        self.cache = OrderedDict()
        self.lock = Lock()
        self.counts = Counter()
        self.bins = [0] * BINS

    def predict(self, payload):
        digest = hmac.digest(self.key, payload, "sha256") if self.capacity else None
        with self.lock:
            previous = self.cache.get(digest)
            if previous is not None:
                self.cache.move_to_end(digest)
                self.counts["cache_hits"] += 1
        if previous is not None:
            return previous
        score = self.model.score(decode(payload))
        if not 0 <= score <= 1:
            raise HTTPException(500, "Model returned an invalid score")
        result = Prediction(model_version=self.model.version, artifact_id=self.model.artifact_id,
                            score=score, deferred=max(score, 1 - score) < self.model.threshold)
        with self.lock:
            self.counts["inferences"] += 1
            self.counts["deferred_inferences"] += int(result.deferred)
            self.bins[min(BINS - 1, int(score * BINS))] += 1
            if self.capacity:
                self.cache[digest] = result
                self.cache.move_to_end(digest)
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
        return result

    def snapshot(self):
        with self.lock:
            return {"model_version": self.model.version, "artifact_id": self.model.artifact_id,
                    "counts": dict(self.counts), "score_histogram": self.bins.copy()}


def demo_image():
    image = Image.new("RGB", (128, 128), "#101010")
    ImageDraw.Draw(image).ellipse((10, 10, 118, 118), fill="#af5639")
    buffer = BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def create_app(model, cache_capacity=0):
    service = Service(model, cache_capacity)
    app = FastAPI(title="Retina Serve", version="1.0")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (Path(__file__).parent / "demo.html").read_text(encoding="utf-8")

    @app.get("/demo-image")
    def sample():
        return Response(demo_image(), media_type="image/png")

    @app.get("/health")
    def health():
        return {"ready": True, "model_version": model.version, "artifact_id": model.artifact_id}

    @app.get("/metrics")
    def metrics():
        return service.snapshot()

    @app.post("/v1/predict", response_model=Prediction)
    async def predict(request: Request):
        media = request.headers.get("content-type", "").split(";", 1)[0].strip()
        try:
            if media not in {"application/octet-stream", "image/png", "image/jpeg"}:
                raise HTTPException(415, "Send raw JPEG or PNG bytes")
            payload = bytearray()
            async for chunk in request.stream():
                if len(payload) + len(chunk) > MAX_BYTES:
                    raise HTTPException(413, "Image exceeds the upload limit")
                payload.extend(chunk)
            if not payload:
                raise HTTPException(422, "Image is empty")
            return await run_in_threadpool(service.predict, bytes(payload))
        except HTTPException:
            with service.lock:
                service.counts["rejected"] += 1
            raise

    return app


def from_environment():
    directory = os.getenv("RETINA_MODEL_DIR")
    if directory:
        model = TorchModel(Path(directory))
    elif os.getenv("RETINA_DEMO") == "1":
        model = Fixture()
    else:
        raise RuntimeError("Set RETINA_MODEL_DIR, or set RETINA_DEMO=1 for the brightness fixture")
    return create_app(model, int(os.getenv("RETINA_CACHE_CAPACITY", "0")))
