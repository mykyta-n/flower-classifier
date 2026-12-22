# Flower classifier

DAI6 Exercise 7. MobileNetV2 flower classification with Hydra and local MLflow tracking. Deployment is pending.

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

## Compare models

From the repository root, after preparing the dataset, run `uv run --locked python train.py`. Hydra reads conf/config.yaml. Preview overrides without training with `uv run --locked python train.py --cfg job model.epochs=5`. For development, compare validation results only. The full command evaluates the selected model on the test set and replaces the local exports on each invocation.

Run `uv run --locked mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001` and open http://127.0.0.1:5001. Select the Flower classifier experiment. Each run stores its configuration, split fingerprint, epoch metrics, curves and classifier head. The winning run also contains the complete model, class order, confusion matrix and classification report.

### First comparison (seed 123)

A frozen ImageNet MobileNetV2 processed two augmented views of each training image once. All three 512-unit heads used the same 5,128 feature vectors and 551 validation photos. Input resolution was 180 × 180 with ImageNet weights trained at 224 × 224. The lowest validation cross-entropy selected both epoch and trial. Patience was three epochs.

| Run | Adam learning rate | Dropout | Selected epoch | Validation loss | Validation accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.001 | 0 | 1 | 0.3955 | 86.21% |
| Slower | 0.0003 | 0 | 1 | 0.3635 | 86.57% |
| Regularized | 0.0003 | 0.30 | 3 | 0.3595 | 87.48% |

The reloaded regularized model classified 490 of 551 held-out photos correctly (88.93%, macro F1 0.8860). This is a single seeded comparison. Keep the test data out of tuning decisions.

For inference, load models/flower.keras and models/classes.json together. The model expects resized RGB pixels scaled to [-1, 1] by flower_data.preprocess. The head alone cannot classify an image.

## Local web application

Keep models/flower.keras and models/classes.json together. Start the server from the project root.

```sh
uv run --locked uvicorn app:app --host 127.0.0.1 --port 8007
```

Open http://127.0.0.1:8007 and select a JPEG or PNG up to 10 MiB and 20 megapixels. Press Classify flower. The ten examples are unmodified photos from the TensorFlow flower dataset. See [photographer credits and source links](data/flower_photos/LICENSE.txt) under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Sample 4 is a sunflower that the first model misclassified as a daisy. Scores only compare the five known classes.

GET /health checks readiness. POST /predict accepts a multipart field named file. See /docs for interactive API documentation.

```sh
curl -F file=@photo.jpg http://127.0.0.1:8007/predict
```

## Local Docker deployment

Build directly from a fresh clone. Git includes the trained model, class labels and ten samples. No training or dataset download is required. The build uses the two model exports and the ten JPEGs listed in .dockerignore. Update that list if SAMPLES changes. Keep the dataset licence with the samples.

```sh
docker build -t flower-classifier:local .
docker run -d --name flower-classifier-local -p 127.0.0.1:8008:8000 flower-classifier:local
docker logs flower-classifier-local
```

Open http://127.0.0.1:8008 after startup. Check readiness and submit an image with:

```sh
curl -f http://127.0.0.1:8008/health
curl -f -F file=@photo.jpg http://127.0.0.1:8008/predict
```

Use `docker stop flower-classifier-local` and `docker start flower-classifier-local` to stop and resume the same container. Recreate it to pick up a rebuilt image. The runtime dependencies in requirements-runtime.txt are pinned to direct versions from uv.lock. Training and tracking packages are unnecessary for inference.

## Continuous integration

GitHub Actions runs on pushes to main, pull requests targeting main and manual dispatch. The Ubuntu runner installs locked dependencies, runs Ruff and enforces the pytest coverage threshold in pyproject.toml. If those checks pass, it builds an image tagged with the commit SHA, starts it and submits a sample photo. On pushes to main, the workflow uses the DOCKERHUB_USERNAME and DOCKERHUB_TOKEN repository secrets to publish the tested image to Docker Hub as `prototype99/flower-classifier` with both the full commit SHA and `latest` tags. Pull requests and manual runs stop after verification.
