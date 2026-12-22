"""Compare classifier heads on identical frozen features, then test the winner."""

import hashlib
import json
from pathlib import Path

import hydra
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from omegaconf import OmegaConf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow import keras

from flower_data import CLASSES, load_split
from flower_model import backbone, classifier


def extract(base, ds, views):
    """Compute each augmented view once for fair comparisons."""
    features, labels = [], []
    for i in range(views):
        for x, y in ds:
            features.append(base(x, training=False).numpy())
            labels.append(y.numpy())
        print("Extracted view", i + 1, flush=True)
    return np.concatenate(features), np.concatenate(labels)


def curves(history):
    """Log the training and validation curves for one run."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["accuracy", "loss"]):
        for prefix in ["", "val_"]:
            values = history[prefix + key]
            ax.plot(range(1, len(values) + 1), values, label=prefix + key)
        ax.set_xlabel("Epoch")
        ax.legend()
    mlflow.log_figure(fig, "curves.png")
    plt.close(fig)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg):
    """Select the lowest validation loss before opening the test split."""
    keras.utils.set_random_seed(cfg.seed)
    data = OmegaConf.to_container(cfg.data, resolve=True)
    views = data.pop("views")
    data["seed"] = cfg.seed
    out = Path(cfg.output)
    out.mkdir(exist_ok=True, parents=True)
    mlflow.set_tracking_uri(cfg.tracking.uri)
    mlflow.set_experiment(cfg.tracking.experiment)
    base = backbone(cfg.data.size, cfg.model.weights)
    train = extract(base, load_split("train", **data), views)
    val = extract(base, load_split("validation", **data), 1)
    results = []
    best_loss = float("inf")
    split_hash = hashlib.sha256(
        (Path(data["root"]) / "splits.csv").read_bytes()
    ).hexdigest()
    for name, trial in cfg.model.trials.items():
        keras.utils.set_random_seed(cfg.seed)
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(
                dict(
                    trial,
                    units=cfg.model.units,
                    seed=cfg.seed,
                    views=views,
                    batch_size=data["batch_size"],
                    epochs=cfg.model.epochs,
                    split_sha256=split_hash,
                )
            )
            mlflow.log_text(OmegaConf.to_yaml(cfg, resolve=True), "config.yaml")
            head = classifier(
                train[0].shape[1], cfg.model.units, trial.dropout, trial.lr
            )
            stop = keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=cfg.model.patience,
                restore_best_weights=True,
            )
            hist = head.fit(
                *train,
                validation_data=val,
                epochs=cfg.model.epochs,
                batch_size=data["batch_size"],
                callbacks=[stop],
                verbose=2,
            ).history
            for i in range(len(hist["loss"])):
                mlflow.log_metrics({k: v[i] for k, v in hist.items()}, step=i + 1)
            curves(hist)
            i = int(np.argmin(hist["val_loss"]))
            metrics = {
                "best_epoch": i + 1,
                "best_val_loss": hist["val_loss"][i],
                "selected_val_accuracy": hist["val_accuracy"][i],
            }
            mlflow.log_metrics(metrics)
            row = dict(name=name, run=run.info.run_id, **trial, **metrics)
            results.append(row)
            head.save(out / "head.keras")
            mlflow.log_artifact(str(out / "head.keras"))
            if metrics["best_val_loss"] < best_loss:
                best_loss = metrics["best_val_loss"]
                winner = row
                keras.Sequential(
                    [keras.Input((data["size"], data["size"], 3)), base, head]
                ).save(out / "flower.keras")
    model = keras.models.load_model(out / "flower.keras", compile=False)
    actual, pred = [], []
    for x, y in load_split("test", **data):
        actual.extend(y.numpy())
        pred.extend(model(x, training=False).numpy().argmax(axis=1))
    report = classification_report(
        actual, pred, target_names=CLASSES, output_dict=True, zero_division=0
    )
    summary = {"trials": results, "winner": winner["name"], "test": report}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    (out / "classes.json").write_text(json.dumps(list(CLASSES)))
    with mlflow.start_run(run_id=winner["run"]):
        mlflow.log_metrics(
            {
                "test_accuracy": report["accuracy"],
                "test_macro_f1": report["macro avg"]["f1-score"],
            }
        )
        chart = ConfusionMatrixDisplay.from_predictions(
            actual, pred, display_labels=CLASSES, xticks_rotation=30
        )
        chart.figure_.tight_layout()
        mlflow.log_figure(chart.figure_, "confusion.png")
        plt.close(chart.figure_)
        for file in ["flower.keras", "classes.json", "results.json"]:
            mlflow.log_artifact(str(out / file))
    print(results, winner["name"], report["accuracy"], flush=True)


if __name__ == "__main__":
    main()
