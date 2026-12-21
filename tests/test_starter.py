import tensorflow as tf

import flower_data
import flower_model


def test_augmentation_produces_model_input_shape():
    image = tf.zeros((1, flower_data.LOAD_HEIGHT, flower_data.LOAD_WIDTH, 3))
    result = flower_data.build_augmentation()(image, training=True)
    assert tuple(result.shape) == (1, 180, 180, 3)


def test_model_uses_same_dimensions_as_dataset():
    assert (flower_model.HEIGHT, flower_model.WIDTH) == (
        flower_data.HEIGHT,
        flower_data.WIDTH,
    )
