import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.cm as cm

from .config import GRADCAM_DIR, IMAGE_SIZE
from .prediction import load_model, preprocess_image


def make_heatmap(model, batch):
    """
    Generate Grad-CAM using the actual MobileNetV2 backbone
    and classification head of the saved model.
    """

    # ---------------------------------------------------------
    # Get layers from the saved model
    # ---------------------------------------------------------

    flip = model.get_layer("random_flip")
    rotation = model.get_layer("random_rotation")
    zoom = model.get_layer("random_zoom")
    translation = model.get_layer("random_translation")
    contrast = model.get_layer("random_contrast")

    base_model = model.get_layer(
        "mobilenetv2_1.00_224"
    )

    pooling = model.get_layer(
        "global_average_pooling"
    )

    dense = model.get_layer(
        "dense_256"
    )

    dropout = model.get_layer(
        "dropout_25"
    )

    predictions_layer = model.get_layer(
        "predictions"
    )

    # ---------------------------------------------------------
    # Forward pass
    #
    # This reproduces the same path used by the trained model.
    # ---------------------------------------------------------

    with tf.GradientTape() as tape:

        x = batch

        # Saved model augmentation layers
        x = flip(
            x,
            training=False,
        )

        x = rotation(
            x,
            training=False,
        )

        x = zoom(
            x,
            training=False,
        )

        x = translation(
            x,
            training=False,
        )

        x = contrast(
            x,
            training=False,
        )

        # IMPORTANT:
        #
        # The saved model contains MobileNetV2
        # preprocess_input internally before the backbone.
        #
        # Therefore we reproduce that preprocessing here.
        x = tf.keras.applications.mobilenet_v2.preprocess_input(
            x
        )

        # -----------------------------------------------------
        # MobileNetV2 feature map
        # -----------------------------------------------------

        conv_output = base_model(
            x,
            training=False,
        )

        # Make sure TensorFlow watches the feature map.
        tape.watch(conv_output)

        # -----------------------------------------------------
        # Classification head
        # -----------------------------------------------------

        pooled = pooling(
            conv_output
        )

        dense_output = dense(
            pooled
        )

        dropped = dropout(
            dense_output,
            training=False,
        )

        predictions = predictions_layer(
            dropped
        )

        # -----------------------------------------------------
        # Select predicted class
        # -----------------------------------------------------

        class_index = tf.argmax(
            predictions[0]
        )

        class_score = predictions[
            0,
            class_index,
        ]

    # ---------------------------------------------------------
    # Calculate gradients
    # ---------------------------------------------------------

    gradients = tape.gradient(
        class_score,
        conv_output,
    )

    if gradients is None:
        raise RuntimeError(
            "Could not calculate Grad-CAM gradients."
        )

    # ---------------------------------------------------------
    # Average gradients across spatial dimensions
    # ---------------------------------------------------------

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(1, 2),
    )

    # Remove batch dimension
    feature_maps = conv_output[0]
    pooled_gradients = pooled_gradients[0]

    # ---------------------------------------------------------
    # Weighted feature maps
    # ---------------------------------------------------------

    heatmap = tf.reduce_sum(
        feature_maps * pooled_gradients,
        axis=-1,
    )

    # Keep positive activations
    heatmap = tf.maximum(
        heatmap,
        0,
    )

    maximum = tf.reduce_max(
        heatmap
    )

    if float(maximum) <= 0:
        raise RuntimeError(
            "Empty Grad-CAM heatmap."
        )

    heatmap = (
        heatmap / maximum
    )

    return heatmap.numpy()


def generate_gradcam(
    image_type: str,
    image_path: str,
    prediction_id: int,
) -> str:

    # ---------------------------------------------------------
    # Load trained model
    # ---------------------------------------------------------

    model = load_model(
        image_type
    )

    # ---------------------------------------------------------
    # Use exactly the same preprocessing as prediction.py
    # ---------------------------------------------------------

    batch = preprocess_image(
        image_path
    )

    # ---------------------------------------------------------
    # Generate heatmap
    # ---------------------------------------------------------

    heatmap = make_heatmap(
        model,
        batch,
    )

    # ---------------------------------------------------------
    # Load original image
    # ---------------------------------------------------------

    original = (
        Image.open(
            image_path
        )
        .convert("RGB")
        .resize(
            IMAGE_SIZE
        )
    )

    # ---------------------------------------------------------
    # Resize heatmap
    # ---------------------------------------------------------

    heatmap_img = Image.fromarray(
        np.uint8(
            heatmap * 255
        )
    ).resize(
        IMAGE_SIZE,
        Image.BILINEAR,
    )

    # ---------------------------------------------------------
    # Apply color map
    # ---------------------------------------------------------

    colored = cm.jet(
        np.asarray(
            heatmap_img
        ) / 255.0
    )[:, :, :3]

    colored = Image.fromarray(
        np.uint8(
            colored * 255
        )
    )

    # ---------------------------------------------------------
    # Overlay
    # ---------------------------------------------------------

    overlay = Image.blend(
        original,
        colored,
        alpha=0.4,
    )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    out_path = (
        GRADCAM_DIR
        / f"gradcam_{prediction_id}.png"
    )

    overlay.save(
        out_path
    )

    return str(
        out_path
    )