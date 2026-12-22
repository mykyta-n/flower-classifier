"""Check data quality and the inputs to the model."""
import shutil

import pytest
import tensorflow as tf

import flower_data as data


def test_duplicate_is_removed(dataset):
    folder = dataset / "flower_photos"
    original = folder / "roses" / "0.jpg"
    shutil.copy(original, folder / "roses" / "copy.jpg")
    assert len(data.split_images(folder)) == 25


def test_conflicting_labels_are_removed(dataset):
    folder = dataset / "flower_photos"
    original = folder / "roses" / "0.jpg"
    shutil.copy(original, folder / "tulips" / "copy.jpg")
    assert len(data.split_images(folder)) == 24


def test_split_is_repeatable(dataset):
    folder = dataset / "flower_photos"
    assert data.split_images(folder) == data.split_images(folder)


def test_batches(dataset):
    for split, count in [("train", 15), ("validation", 5), ("test", 5)]:
        images, labels = next(iter(data.load_split(split, dataset)))
        assert images.shape == (count, 180, 180, 3)
        assert set(labels.numpy()) == {0, 1, 2, 3, 4}
        assert tf.reduce_min(images) >= -1
        assert tf.reduce_max(images) <= 1


def test_invalid_split(dataset):
    with pytest.raises(ValueError):
        data.load_split("unknown", dataset)


def test_bad_archive(tmp_path):
    (tmp_path / "flower_photos.tgz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Unexpected download"):
        data.prepare_dataset(tmp_path)
