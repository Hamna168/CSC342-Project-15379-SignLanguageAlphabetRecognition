"""Model builders for CSC-342(L) Transfer Learning Project (TL-06).

Implements all three required configurations for three-way comparison:
  1. Custom CNN (trained from scratch on [0, 1]-scaled images)
  2. VGG16 Feature Extraction (ImageNet weights, convolutional base frozen)
  3. VGG16 Fine-Tuning (top convolutional block unfrozen with low learning rate)
"""

from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from src.config import (
    CUSTOM_CNN_LR,
    INPUT_SHAPE,
    NUM_CLASSES,
    VGG16_FE_LR,
    VGG16_FT_LR,
    VGG16_UNFREEZE_LAYERS,
)


def build_custom_cnn(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = CUSTOM_CNN_LR,
) -> tf.keras.Model:
    """Build a Custom Convolutional Neural Network trained from scratch.

    Architecture:
      - 4 convolutional blocks (Conv2D -> BatchNorm -> ReLU -> MaxPooling2D -> Dropout)
        with filter progression 32 -> 64 -> 128 -> 256
      - GlobalAveragePooling2D to reduce overfitting and parameter count
      - Dense(256, ReLU) -> BatchNorm -> Dropout(0.5)
      - Dense(num_classes, Softmax)
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1_1")(inputs)
    x = layers.BatchNormalization(name="bn1_1")(x)
    x = layers.Activation("relu", name="relu1_1")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False, name="conv1_2")(x)
    x = layers.BatchNormalization(name="bn1_2")(x)
    x = layers.Activation("relu", name="relu1_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.20, name="drop1")(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2_1")(x)
    x = layers.BatchNormalization(name="bn2_1")(x)
    x = layers.Activation("relu", name="relu2_1")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False, name="conv2_2")(x)
    x = layers.BatchNormalization(name="bn2_2")(x)
    x = layers.Activation("relu", name="relu2_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.25, name="drop2")(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3_1")(x)
    x = layers.BatchNormalization(name="bn3_1")(x)
    x = layers.Activation("relu", name="relu3_1")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False, name="conv3_2")(x)
    x = layers.BatchNormalization(name="bn3_2")(x)
    x = layers.Activation("relu", name="relu3_2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.30, name="drop3")(x)

    # Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False, name="conv4_1")(x)
    x = layers.BatchNormalization(name="bn4_1")(x)
    x = layers.Activation("relu", name="relu4_1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool4")(x)
    x = layers.Dropout(0.35, name="drop4")(x)

    # Classification Head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, use_bias=False, name="fc1")(x)
    x = layers.BatchNormalization(name="bn_fc1")(x)
    x = layers.Activation("relu", name="relu_fc1")(x)
    x = layers.Dropout(0.50, name="drop_fc1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Custom_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_vgg16_feature_extractor(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = VGG16_FE_LR,
) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build VGG16 with ImageNet weights and ALL convolutional layers frozen.

    Returns:
        (model, base_model) so the exact same base_model can be unfrozen for fine-tuning.
    """
    base_model = tf.keras.applications.VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = False  # Freeze all pretrained convolutional layers

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="bn_fc1")(x)
    x = layers.Dropout(0.50, name="drop_fc1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="VGG16_Feature_Extraction")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def prepare_vgg16_fine_tuning(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    unfreeze_last_n: int = VGG16_UNFREEZE_LAYERS,
    learning_rate: float = VGG16_FT_LR,
) -> tf.keras.Model:
    """Unfreeze the top convolutional block of VGG16 and recompile with a low LR.

    With VGG16's 19-layer conv base (`include_top=False`), the last 4 layers
    correspond to `block5_conv1`, `block5_conv2`, `block5_conv3`, and `block5_pool`.
    Keeping earlier blocks frozen preserves general low-level edge/texture features
    while allowing block 5 to adapt high-level representations to ASL hand signs.
    """
    base_model.trainable = True

    if unfreeze_last_n <= 0 or unfreeze_last_n >= len(base_model.layers):
        raise ValueError(
            f"unfreeze_last_n must be between 1 and {len(base_model.layers) - 1}, got {unfreeze_last_n}"
        )

    for layer in base_model.layers[:-unfreeze_last_n]:
        layer.trainable = False
    for layer in base_model.layers[-unfreeze_last_n:]:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
