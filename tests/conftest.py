"""A small, disposable flower dataset shared by the tests."""
import csv

import pytest
from PIL import Image

import flower_data as data


@pytest.fixture
def dataset(tmp_path):
    """Make five small images for each class and save their split."""
    folder = tmp_path / "flower_photos"
    for i, label in enumerate(data.CLASSES):
        directory = folder / label
        directory.mkdir(parents=True)
        for j in range(5):
            image = Image.new("RGB", (40, 40), (i * 50, j * 50, 0))
            image.save(directory / f"{j}.jpg")

    with (tmp_path / "splits.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "split"])
        writer.writerows(data.split_images(folder))
    return tmp_path
