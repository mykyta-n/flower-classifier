"""Check data quality and the inputs to the model."""

import shutil

import pytest
import tensorflow as tf

import flower_data as data


def test_duplicate_is_removed(dataset, cfg):
    folder = dataset / "flower_photos"
    original = folder / "roses" / "0.jpg"
    shutil.copy(original, folder / "roses" / "copy.jpg")
    assert len(data.split_images(folder, cfg)) == 25


def test_conflicting_labels_are_removed(dataset, cfg):
    folder = dataset / "flower_photos"
    original = folder / "roses" / "0.jpg"
    shutil.copy(original, folder / "tulips" / "copy.jpg")
    assert len(data.split_images(folder, cfg)) == 24


def test_split_is_repeatable(dataset, cfg):
    folder = dataset / "flower_photos"
    assert data.split_images(folder, cfg) == data.split_images(folder, cfg)


def test_batches(dataset, cfg):
    for split, count in [("train", 15), ("validation", 5), ("test", 5)]:
        images, labels = next(iter(data.load_split(split, cfg)))
        assert images.shape == (count, 180, 180, 3)
        assert set(labels.numpy()) == {0, 1, 2, 3, 4}
        assert tf.reduce_min(images) >= -1
        assert tf.reduce_max(images) <= 1


def test_invalid_split(dataset, cfg):
    with pytest.raises(ValueError):
        data.load_split("unknown", cfg)


def test_bad_archive(tmp_path, cfg):
    (tmp_path / "flower_photos.tgz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Unexpected download"):
        data.prepare_dataset(cfg)


def test_holdout_fraction(dataset, cfg):
    """Two of five photos per class go to each holdout when set to 40%."""
    cfg.data.holdout_per_split = 0.4
    rows = data.split_images(dataset / cfg.data.photos, cfg)
    splits = [split for _, split in rows]
    assert splits.count("validation") == splits.count("test") == 10
    assert splits.count("train") == 5
