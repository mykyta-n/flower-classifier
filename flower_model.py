"""Frozen feature extractor and trainable flower classifier."""

from tensorflow import keras

from flower_data import preprocess, read_image


def backbone(cfg):
    """Reuse ImageNet features without updating the convolutional layers."""
    size = cfg.data.size
    base = keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(size, size, 3),
        pooling=cfg.model.pooling,
        weights=cfg.model.weights,
    )
    base.trainable = False
    return base


def classifier(features, cfg, trial):
    """Learn a five-class decision from pooled image features."""
    head = keras.Sequential(
        [
            keras.Input((features,)),
            keras.layers.Dense(cfg.model.units, activation=cfg.model.activation),
            keras.layers.Dropout(trial.dropout),
            keras.layers.Dense(len(cfg.data.classes), activation="softmax"),
        ]
    )
    optimizer = keras.optimizers.get(cfg.model.optimizer)
    optimizer.learning_rate = trial.lr
    head.compile(
        optimizer=optimizer,
        loss=cfg.model.loss,
        metrics=["accuracy"],
    )
    return head


def predict_image(model, image_path, image_cat):
    """Predict one photo using the training input convention."""
    image = preprocess(read_image(str(image_path), size=model.input_shape[1]))
    return image_cat[int(model(image[None], training=False)[0].numpy().argmax())]
