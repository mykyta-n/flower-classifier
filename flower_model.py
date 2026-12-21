import numpy as np
import tensorflow as tf
from keras.layers import Dense
from keras.optimizers import Adam
from tensorflow import keras

from flower_data import CLASSES, HEIGHT, WIDTH, load_split, preprocess, read_image


def build_model():
    """Build and compile the transfer-learning model based on MobileNetV2 (a much smaller/lighter backbone than ResNet101)."""
    imported_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(HEIGHT, WIDTH, 3),
        pooling="avg",
        classes=len(CLASSES),
        weights="imagenet",
    )
    for layer in imported_model.layers:
        layer.trainable = False

    imported_model.summary()

    dnn_model = keras.Sequential()
    dnn_model.add(imported_model)
    # dnn_model.add(Flatten())
    dnn_model.add(Dense(512, activation="relu"))
    dnn_model.add(Dense(len(CLASSES), activation="softmax"))

    dnn_model.compile(
        optimizer=Adam(), loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return dnn_model


def train_model(dnn_model, train_set, validation_set, epochs=10):
    """Train the model and return the training history."""
    history = dnn_model.fit(train_set, validation_data=validation_set, epochs=epochs)
    return history


def predict_image(dnn_model, image_path, image_cat):
    """Run inference on a single image and print the predicted category."""
    image = preprocess(read_image(str(image_path)))[None, ...]
    model_pred = dnn_model.predict(image)
    print(model_pred)
    predicted_class = image_cat[np.argmax(model_pred)]
    print("The predicted category is", predicted_class)
    return predicted_class


def main():
    """Train using validation feedback and reserve the test split for final scoring."""
    train_set = load_split("train")
    validation_set = load_split("validation")
    train_model(build_model(), train_set, validation_set)


if __name__ == "__main__":
    main()
