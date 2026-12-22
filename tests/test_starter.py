import tensorflow as tf

import flower_data
import flower_model


def test_augmentation_produces_model_input_shape(cfg):
    image = tf.zeros((1, cfg.data.load_size, cfg.data.load_size, 3))
    result = flower_data.build_augmentation(cfg)(image, training=True)
    assert tuple(result.shape) == (1, 180, 180, 3)


def test_model_uses_same_dimensions_as_dataset(cfg):
    cfg.model.weights = None
    base = flower_model.backbone(cfg)
    assert base.input_shape[1:] == (cfg.data.size, cfg.data.size, 3)
    assert not base.trainable_weights


def test_classifier_outputs_probabilities(cfg):
    head = flower_model.classifier(16, cfg, cfg.model.trials.regularized)
    probabilities = head(tf.ones((2, 16)), training=False)
    assert probabilities.shape == (2, len(cfg.data.classes))
    tf.debugging.assert_near(tf.reduce_sum(probabilities, axis=1), tf.ones(2))
