# Flower classifier

DAI6 Exercise 7. Only the import order and spacing of the starter scripts have changed. Training and deployment are pending.

## Local setup

Use Python 3.11 and uv from the project directory.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked dvc status
```

Select `.venv/bin/python` in PyCharm. The tests use a synthetic image and do not download data or weights.

Git tracks source code and configuration. DVC will track the dataset once the original photos have been split into training, validation and test sets. Only training images should be augmented.
