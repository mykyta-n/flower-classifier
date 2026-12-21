import csv

import pytest
import tensorflow as tf

import flower_data as data


def test_partition_and_preprocessing(tmp_path):
    folder = tmp_path / "flower_photos"
    for i, label in enumerate(data.CLASSES):
        directory = folder / label
        directory.mkdir(parents=True)
        for j in range(10):
            image = tf.fill([15, 15, 3], tf.cast(i * 40 + j * 3, tf.uint8))
            (directory / f"{j}.jpg").write_bytes(tf.io.encode_jpeg(image).numpy())
    (directory / "copy.jpg").write_bytes((directory / "0.jpg").read_bytes())
    conflict = tf.io.encode_jpeg(
        tf.fill([15, 15, 3], tf.constant(254, tf.uint8))
    ).numpy()
    for label in data.CLASSES[:2]:
        (folder / label / "conflict.jpg").write_bytes(conflict)
    rows = data.split_images(folder)
    assert all("conflict" not in name for name, _ in rows)
    assert rows == data.split_images(folder)
    assert len(rows) == len(dict(rows)) == 50
    with (tmp_path / "splits.csv").open("w") as f:
        csv.writer(f).writerows([("path", "split"), *rows])
    for split in ("train", "validation", "test"):
        ds = data.load_split(split, tmp_path, batch_size=50)
        images, labels = next(iter(ds))
        assert set(labels.numpy()) == set(range(5))
        assert images.shape[1:] == (180, 180, 3)
        assert tf.reduce_max(tf.abs(images)) <= 1
        if split != "train":
            tf.debugging.assert_equal(images, next(iter(ds))[0])
    with pytest.raises(ValueError):
        data.load_split("unknown", tmp_path)
