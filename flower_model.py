"""Frozen feature extractor and trainable flower classifier."""

from tensorflow import keras

from flower_data import CLASSES, preprocess, read_image


def backbone(size, weights):
    """Reuse ImageNet features without updating the convolutional layers."""
    base = keras.applications.MobileNetV2(
        include_top=False, input_shape=(size, size, 3), pooling="avg", weights=weights
    )
    base.trainable = False
    return base


def classifier(features, units, dropout, lr):
    """Learn a five-class decision from pooled image features."""
    head = keras.Sequential(
        [
            keras.Input((features,)),
            keras.layers.Dense(units, activation="relu"),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(len(CLASSES), activation="softmax"),
        ]
    )
    head.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return head


def predict_image(model, image_path, image_cat=CLASSES):
    """Predict one photo using the training input convention."""
    image = preprocess(read_image(str(image_path), size=model.input_shape[1]))
    return image_cat[int(model(image[None], training=False)[0].numpy().argmax())]
