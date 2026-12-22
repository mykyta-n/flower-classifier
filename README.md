# Flower classifier

DAI6 Exercise 7 · Nabokov Mykyta

[Try the app](https://flowers-539753752646.europe-west1.run.app/) · [API docs](https://flowers-539753752646.europe-west1.run.app/docs)

Upload a JPEG or PNG or choose a sample. The app always predicts one of five flowers (daisy, dandelion, rose, sunflower or tulip). The MobileNetV2 model classified 490 of 551 test images correctly (88.93%).

## Run locally

The trained model and [credited sample photos](data/flower_photos/LICENSE.txt) are included. From the project root, use Python 3.11 and uv.

```sh
uv sync --locked
uv run --locked uvicorn app:app --port 8007
```

Open [localhost:8007](http://127.0.0.1:8007). To run the published image instead, use Docker.

```sh
docker run --rm -p 127.0.0.1:8007:8000 prototype99/flower-classifier:latest
```

## Train and compare models

Hydra reads [conf/config.yaml](conf/config.yaml). Data preparation creates a 70/15/15 train, validation and test split. DVC tracks the archive and split locally. Training selects the lowest validation loss across three configurations and evaluates the winner on the test set.

```sh
uv run --locked python flower_data.py
uv run --locked dvc status
uv run --locked python train.py output=models/experiment
uv run --locked mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

View runs in [MLflow](http://127.0.0.1:5001). The output override keeps the bundled model intact.

## Tests and deployment

```sh
uv run --locked ruff check .
uv run --locked pytest -q
```

[GitHub Actions](.github/workflows/ci.yml) checks Ruff, enforces 75% test coverage and verifies a prediction in Docker. Successful pushes to main publish the image to [Docker Hub](https://hub.docker.com/r/prototype99/flower-classifier/tags). Cloud Run deployment is manual through Artifact Registry.
