import tensorflow as tf

import flower_data
import flower_model


def test_augmentation_produces_model_input_shape():
    image = tf.zeros((1, flower_data.LOAD_HEIGHT, flower_data.LOAD_WIDTH, 3))
    result = flower_data.build_augmentation()(image, training=True)
    assert tuple(result.shape) == (1, 180, 180, 3)


def test_model_uses_same_dimensions_as_dataset():
    base = flower_model.backbone(flower_data.HEIGHT, None)
    assert base.input_shape[1:] == (flower_data.HEIGHT, flower_data.WIDTH, 3)
    assert not base.trainable_weights


def test_classifier_outputs_probabilities():
    head = flower_model.classifier(16, 8, 0.3, 0.0003)
    probabilities = head(tf.ones((2, 16)), training=False)
    assert probabilities.shape == (2, len(flower_data.CLASSES))
    tf.debugging.assert_near(tf.reduce_sum(probabilities, axis=1), tf.ones(2))
