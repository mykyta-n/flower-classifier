"""Prepare and load the TensorFlow flower photos without mixing source images."""

import csv
import hashlib
import random
import tarfile
import urllib.request
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers


def prepare_dataset(cfg):
    """Verify the archive and extract labelled JPEGs and the licence."""
    data = cfg.data
    root = Path(data.root)
    root.mkdir(exist_ok=True, parents=True)
    archive = root / data.archive
    if not archive.exists():
        urllib.request.urlretrieve(data.url, archive)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != data.sha256:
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
                    and path.parts[1] in data.classes
                    and path.suffix == ".jpg"
                )
            ):
                continue
            (root / data.photos / path.relative_to("flower_photos")).parent.mkdir(
                parents=True, exist_ok=True
            )
            (root / data.photos / path.relative_to("flower_photos")).write_bytes(
                source.extractfile(member).read()
            )
    rows = split_images(root / data.photos, cfg)
    with (root / data.splits).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "split"])
        writer.writerows(rows)
    return rows


def split_images(folder, cfg):
    """Split unique decoded images separately per class using a fixed seed."""
    rng = random.Random(cfg.seed)
    classes = cfg.data.classes
    fraction = cfg.data.holdout_per_split
    if not 0 < fraction < 0.5:
        raise ValueError("Each holdout fraction must be between 0 and 0.5")
    seen = {}
    rows = []
    for label in classes:
        for path in sorted((folder / label).glob("*.jpg")):
            pixels = tf.io.decode_jpeg(tf.io.read_file(str(path)), channels=3)
            key = hashlib.sha256(pixels.numpy().tobytes()).digest()
            seen.setdefault(key, []).append(path.relative_to(folder))
    by_label = {label: [] for label in classes}
    for copies in seen.values():
        labels = {path.parent.name for path in copies}
        if len(labels) > 1:
            print("Excluded conflicting labels:", *copies)
            continue
        first = copies[0]
        by_label[first.parent.name].append(first.as_posix())
    for label, paths in by_label.items():
        rng.shuffle(paths)
        holdout = round(len(paths) * fraction)
        if holdout < 1 or 2 * holdout >= len(paths):
            raise ValueError(f"Too few images for {label}")
        for split, subset in [
            ("train", paths[2 * holdout :]),
            ("validation", paths[:holdout]),
            ("test", paths[holdout : 2 * holdout]),
        ]:
            rows.extend((name, split) for name in subset)
            print(label, split, len(subset))
    return rows


def build_augmentation(cfg):
    """Generate fresh variations for training batches only."""
    data, seed = cfg.data, cfg.seed
    return tf.keras.Sequential(
        [
            layers.RandomRotation(data.rotation, seed=seed),
            layers.RandomCrop(data.size, data.size, seed=seed + 1),
            layers.RandomFlip(data.flip, seed=seed + 2),
            layers.RandomContrast(data.contrast, seed=seed + 3),
        ],
        name="data_augmentation",
    )


def read_image(path, size):
    """Decode and resize one RGB image."""
    image = tf.io.decode_image(
        tf.io.read_file(path), channels=3, expand_animations=False
    )
    size = (size, size)
    return tf.image.resize(image, size)


def preprocess(images):
    """Use MobileNetV2 input scaling for every split and inference."""
    return tf.keras.applications.mobilenet_v2.preprocess_input(
        tf.clip_by_value(images, 0.0, 255.0)
    )


def load_split(split, cfg):
    """Build batches from the saved partition without loading all pixels at once."""
    data = cfg.data
    root = Path(data.root)
    with (root / data.splits).open() as stream:
        paths = [row["path"] for row in csv.DictReader(stream) if row["split"] == split]
    if not paths:
        raise ValueError(f"Unknown or empty partition: {split}")
    filenames = [str(root / data.photos / path) for path in paths]
    classes = list(data.classes)
    labels = [classes.index(Path(path).parent.name) for path in paths]
    ds = tf.data.Dataset.from_tensor_slices((filenames, labels))
    training = split == "train"
    if training:
        ds = ds.shuffle(len(paths), seed=cfg.seed)
    size = data.load_size if training else data.size
    ds = ds.map(
        lambda path, y: (read_image(path, size), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).batch(data.batch_size)
    if training:
        augment = build_augmentation(cfg)
        ds = ds.map(lambda x, y: (augment(x, training=True), y))
    return ds.map(lambda x, y: (preprocess(x), y)).prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    import hydra

    @hydra.main(version_base=None, config_path="conf", config_name="config")
    def main(cfg):
        """Prepare the data using the same configuration as training."""
        prepare_dataset(cfg)

    main()
