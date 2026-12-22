"""Local flower classification service."""

import json
from contextlib import asynccontextmanager
from pathlib import Path

import tensorflow as tf
import yaml
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from flower_data import preprocess

ROOT = Path(__file__).resolve().parent
with (ROOT / "conf/config.yaml").open() as stream:
    config = yaml.safe_load(stream)
CLASSES = tuple(config["data"]["classes"])
SAMPLES = config["app"]["samples"]
PHOTOS = ROOT / config["data"]["root"] / config["data"]["photos"]


@asynccontextmanager
async def lifespan(service: FastAPI):
    """Load and validate the exported model and class mapping once."""
    folder = ROOT / config["output"]
    labels = json.loads((folder / config["files"]["labels"]).read_text())
    model = tf.keras.models.load_model(folder / config["files"]["model"], compile=False)
    if tuple(labels) != CLASSES or model.output_shape[-1] != len(labels):
        raise RuntimeError("The model and class mapping do not match.")
    service.state.model = model
    service.state.labels = labels
    yield


app = FastAPI(title="Flower classifier", lifespan=lifespan)


@app.get("/")
def index():
    """Serve the upload form."""
    return FileResponse(ROOT / config["app"]["template"])


@app.get("/health")
def health():
    """Check that the server has finished startup."""
    return {"status": "ready"}


@app.get("/samples/{index}")
def sample(index: int):
    """Serve a fixed example from the local test split."""
    if 0 <= index < len(SAMPLES):
        path = PHOTOS / SAMPLES[index]
        if path.is_file():
            return FileResponse(path)
    raise HTTPException(404, "Sample unavailable")


@app.post("/predict")
def predict(file: UploadFile):
    """Classify a JPEG or PNG and return probabilities in descending order."""
    if file.size and file.size > 10 * 1024 * 1024:
        raise HTTPException(413, "Choose an image up to 10 MB.")
    model = app.state.model
    try:
        with Image.open(file.file, formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > 20000000:
                raise HTTPException(413, "Choose an image up to 20 megapixels.")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            pixels = tf.image.resize(tf.convert_to_tensor(rgb), model.input_shape[1:3])
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        SyntaxError,
    ) as exc:
        raise HTTPException(400, "Choose a readable JPEG or PNG image.") from exc
    scores = model(preprocess(pixels)[None, ...], training=False)[0].numpy()
    probabilities = {
        app.state.labels[i]: float(scores[i]) for i in scores.argsort()[::-1]
    }
    label = next(iter(probabilities))
    return {
        "prediction": label,
        "confidence": probabilities[label],
        "probabilities": probabilities,
    }
