"""A small, disposable flower dataset shared by the tests."""

import csv
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from PIL import Image

import flower_data as data


@pytest.fixture
def cfg(tmp_path):
    """Use the project settings with an isolated data folder."""
    config = OmegaConf.load(Path(__file__).parents[1] / "conf/config.yaml")
    config.data.root = str(tmp_path)
    return config


@pytest.fixture
def dataset(tmp_path, cfg):
    """Make five small images for each class and save their split."""
    folder = tmp_path / "flower_photos"
    for i, label in enumerate(cfg.data.classes):
        directory = folder / label
        directory.mkdir(parents=True)
        for j in range(5):
            image = Image.new("RGB", (40, 40), (i * 50, j * 50, 0))
            image.save(directory / f"{j}.jpg")

    with (tmp_path / "splits.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "split"])
        writer.writerows(data.split_images(folder, cfg))
    return tmp_path
