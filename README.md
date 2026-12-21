# Flower classifier

DAI6 Exercise 7. The dataset is prepared for MobileNetV2. Training and deployment are pending.

## Local setup

Use Python 3.11 and uv from the project directory.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked dvc status
```

Select `.venv/bin/python` in PyCharm. The tests use a synthetic image and do not download data or weights.

## Prepare the dataset

Run `uv run --locked python flower_data.py` from the project root. This downloads the TensorFlow flower archive if missing, checks SHA-256, extracts the original photos and licence, then writes data/splits.csv. Keep data/flower_photos reserved for the extracted dataset. DVC tracks the archive and split file locally. There is no remote storage configured. On a fresh clone rerun preparation and check `uv run --locked dvc status`.

Of 3,670 files, two redundant copies were dropped and both copies of 15922772266_1167a06620.jpg were excluded because the labels disagree. Deduplication compares decoded pixels. A seeded shuffle (123) within each class reserves 15% each for validation and test, rounded per class. This leaves 2,564 training, 551 validation and 551 test photos.

Training batches use random rotation, crop, horizontal flip and contrast. Validation, test and inference use deterministic RGB resizing. All paths scale pixels to the MobileNetV2 range of [-1, 1]. Use validation for tuning and reserve test scores for the final model.
