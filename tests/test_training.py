"""Check the training workflow without downloading pretrained weights."""

import json

import mlflow

import train


def test_training_saves_best_model(dataset, monkeypatch, cfg):
    """Run a short experiment in a temporary directory."""
    monkeypatch.chdir(dataset)
    cfg.data.size = 32
    cfg.data.load_size = 36
    cfg.data.views = 1
    cfg.model.weights = None
    cfg.model.epochs = 1
    cfg.model.units = 8

    previous_uri = mlflow.get_tracking_uri()
    try:
        train.main(cfg)
    finally:
        mlflow.set_tracking_uri(previous_uri)

    output = dataset / cfg.output
    results = json.loads((output / "results.json").read_text())
    assert (output / "flower.keras").is_file()
    assert len(results["trials"]) == 3
    best = min(results["trials"], key=lambda trial: trial["best_val_loss"])
    assert results["winner"] == best["name"]
