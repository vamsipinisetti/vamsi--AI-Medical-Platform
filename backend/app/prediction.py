"""Model loading + TensorFlow inference."""

import numpy as np
import tensorflow as tf
from PIL import Image

from .config import IMAGE_SIZE, TASKS, model_path


# Models are loaded once and cached in memory.
_loaded_models = {}


def model_available(image_type: str) -> bool:
    """Check whether the requested model exists."""
    return model_path(image_type).exists()


def load_model(image_type: str):
    """Load and cache the TensorFlow model."""

    if image_type not in TASKS:
        raise ValueError(
            f"Unknown image type: {image_type}"
        )

    if not model_available(image_type):
        raise FileNotFoundError(
            f"{TASKS[image_type]['model_file']} not found. "
            "Train it first."
        )

    if image_type not in _loaded_models:
        _loaded_models[image_type] = (
            tf.keras.models.load_model(
                model_path(image_type)
            )
        )

    return _loaded_models[image_type]


def preprocess_image(image_file) -> np.ndarray:
    """
    Prepare an uploaded image for the model.

    IMPORTANT:
    The trained model already contains MobileNetV2
    preprocess_input() internally.

    Therefore the API must NOT call
    mobilenet_v2.preprocess_input() here.
    """

    img = (
        Image.open(image_file)
        .convert("RGB")
        .resize(IMAGE_SIZE)
    )

    array = np.array(
        img,
        dtype="float32",
    )

    # Do NOT divide by 255.
    # Do NOT call MobileNetV2 preprocess_input().
    #
    # The saved model performs preprocessing internally.

    return np.expand_dims(
        array,
        axis=0,
    )


def predict(
    image_type: str,
    image_file,
):
    """
    Run model prediction.

    Returns:
        predicted_class,
        confidence,
        probabilities
    """

    model = load_model(
        image_type
    )

    classes = TASKS[
        image_type
    ]["classes"]

    batch = preprocess_image(
        image_file
    )

    outputs = model.predict(
        batch,
        verbose=0,
    )[0]

    probabilities = {
        class_name: float(probability)
        for class_name, probability in zip(
            classes,
            outputs,
        )
    }

    predicted_class = max(
        probabilities,
        key=probabilities.get,
    )

    confidence = probabilities[
        predicted_class
    ]

    return (
        predicted_class,
        confidence,
        probabilities,
    )