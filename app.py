"""Local flower classification service."""

import json
from contextlib import asynccontextmanager
from pathlib import Path

import tensorflow as tf
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from flower_data import CLASSES, preprocess

ROOT = Path(__file__).resolve().parent
SAMPLES = [
    "daisy/176375506_201859bb92_m.jpg",
    "dandelion/17457028309_95514c8d02_n.jpg",
    "roses/22385375599_1faf334f5d_n.jpg",
    "sunflowers/9558628596_722c29ec60_m.jpg",
    "tulips/16594995743_ce72c61201_n.jpg",
    "daisy/14716799982_ed6d626a66.jpg",
    "dandelion/19602790836_912d38aaa8.jpg",
    "roses/3065719996_c16ecd5551.jpg",
    "sunflowers/35477171_13cb52115c_n.jpg",
    "tulips/7055500907_dcf2bb50e0.jpg",
]


@asynccontextmanager
async def lifespan(service: FastAPI):
    """Load and validate the exported model and class mapping once."""
    folder = ROOT / "models"
    labels = json.loads((folder / "classes.json").read_text())
    model = tf.keras.models.load_model(folder / "flower.keras", compile=False)
    if tuple(labels) != CLASSES or model.output_shape[-1] != len(labels):
        raise RuntimeError("The model and class mapping do not match.")
    service.state.model = model
    service.state.labels = labels
    yield


app = FastAPI(title="Flower classifier", lifespan=lifespan)


@app.get("/")
def index():
    """Serve the upload form."""
    return FileResponse(ROOT / "templates/index.html")


@app.get("/health")
def health():
    """Check that the server has finished startup."""
    return {"status": "ready"}


@app.get("/samples/{index}")
def sample(index: int):
    """Serve a fixed example from the local test split."""
    if 0 <= index < len(SAMPLES):
        path = ROOT / "data/flower_photos" / SAMPLES[index]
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
