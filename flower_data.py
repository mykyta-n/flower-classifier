"""Prepare and load the TensorFlow flower photos without mixing source images."""

import csv
import hashlib
import random
import tarfile
import urllib.request
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers

HEIGHT, WIDTH = 180, 180
LOAD_HEIGHT, LOAD_WIDTH = 200, 200
SEED = 123
TRAINING_BATCH_SIZE = 32
CLASSES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
DATA = Path(__file__).resolve().parent / "data"
URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
SHA256 = "4c54ace7911aaffe13a365c34f650e71dd5bf1be0a58b464e5a7183e3e595d9c"


def prepare_dataset(root=DATA):
    """Verify the archive and extract only labelled JPEGs and the licence."""
    root.mkdir(exist_ok=True, parents=True)
    archive = root / "flower_photos.tgz"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(
                f"Unexpected download. Check or remove {archive} before retrying."
            )
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            path = Path(member.name)
            if not member.isfile() or not (
                path.as_posix() == "flower_photos/LICENSE.txt"
                or (
                    len(path.parts) == 3
                    and path.parts[0] == "flower_photos"
                    and path.parts[1] in CLASSES
                    and path.suffix == ".jpg"
                )
            ):
                continue
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(source.extractfile(member).read())
    rows = split_images(root / "flower_photos")
    with (root / "splits.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "split"])
        writer.writerows(rows)
    return rows


def split_images(folder, seed=SEED):
    """Split unique decoded images separately per class using a fixed seed."""
    rng = random.Random(seed)
    seen = {}
    rows = []
    for label in CLASSES:
        for path in sorted((folder / label).glob("*.jpg")):
            pixels = tf.io.decode_jpeg(tf.io.read_file(str(path)), channels=3)
            key = hashlib.sha256(pixels.numpy().tobytes()).digest()
            seen.setdefault(key, []).append(path.relative_to(folder))
    by_label = {label: [] for label in CLASSES}
    for copies in seen.values():
        labels = {path.parent.name for path in copies}
        if len(labels) > 1:
            print("Excluded conflicting labels:", *copies)
            continue
        first = copies[0]
        by_label[first.parent.name].append(first.as_posix())
    for label, paths in by_label.items():
        rng.shuffle(paths)
        holdout = round(len(paths) * 0.15)
        if holdout < 1:
            raise ValueError(f"Too few images for {label}")
        for split, subset in [
            ("train", paths[2 * holdout :]),
            ("validation", paths[:holdout]),
            ("test", paths[holdout : 2 * holdout]),
        ]:
            rows.extend((name, split) for name in subset)
            print(label, split, len(subset))
    return rows


def build_augmentation(size=HEIGHT, rotation=0.1, contrast=0.15, seed=SEED):
    """Generate fresh variations for training batches only."""
    return tf.keras.Sequential(
        [
            layers.RandomRotation(rotation, seed=seed),
            layers.RandomCrop(size, size, seed=seed + 1),
            layers.RandomFlip("horizontal", seed=seed + 2),
            layers.RandomContrast(contrast, seed=seed + 3),
        ],
        name="data_augmentation",
    )


def read_image(path, training=False, size=HEIGHT, load_size=LOAD_HEIGHT):
    """Decode RGB pixels and resize for training or prediction."""
    image = tf.io.decode_image(
        tf.io.read_file(path), channels=3, expand_animations=False
    )
    size = (load_size, load_size) if training else (size, size)
    return tf.image.resize(image, size)


def preprocess(images):
    """Use MobileNetV2 input scaling for every split and inference."""
    return tf.keras.applications.mobilenet_v2.preprocess_input(
        tf.clip_by_value(images, 0.0, 255.0)
    )


def load_split(
    split,
    root=DATA,
    batch_size=TRAINING_BATCH_SIZE,
    size=HEIGHT,
    load_size=LOAD_HEIGHT,
    rotation=0.1,
    contrast=0.15,
    seed=SEED,
):
    """Build batches from the saved partition without loading all pixels at once."""
    root = Path(root)
    with (root / "splits.csv").open() as stream:
        paths = [row["path"] for row in csv.DictReader(stream) if row["split"] == split]
    if not paths:
        raise ValueError(f"Unknown or empty partition: {split}")
    filenames = [str(root / "flower_photos" / path) for path in paths]
    labels = [CLASSES.index(Path(path).parent.name) for path in paths]
    ds = tf.data.Dataset.from_tensor_slices((filenames, labels))
    training = split == "train"
    if training:
        ds = ds.shuffle(len(paths), seed=seed)
    ds = ds.map(
        lambda path, y: (read_image(path, training, size, load_size), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).batch(batch_size)
    if training:
        augment = build_augmentation(size, rotation, contrast, seed)
        ds = ds.map(lambda x, y: (augment(x, training=True), y))
    return ds.map(lambda x, y: (preprocess(x), y)).prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    prepare_dataset()
