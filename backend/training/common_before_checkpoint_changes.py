"""Shared training helpers for MedVision AI.

Skin-model training configuration is tuned for:
    - 10,015 total skin images
    - 7 classes
    - 80/20 validation split
    - MobileNetV2 ImageNet transfer learning

Training strategy:
    Stage 1 -> train classification head
    Stage 2 -> fine-tune upper MobileNetV2 layers

The goal is to improve validation accuracy while avoiding
over-training the majority NV class.
"""

import json
import sys
from pathlib import Path

import tensorflow as tf


sys.path.append(
    str(Path(__file__).resolve().parent.parent)
)


from app.config import (  # noqa: E402
    BATCH_SIZE,
    DATASETS_DIR,
    EPOCHS,
    IMAGE_SIZE,
    LEARNING_RATE,
    MODELS_DIR,
    OUTPUTS_DIR,
    VALIDATION_SPLIT,
)


# ============================================================
# DATASET LOADING
# ============================================================

def load_datasets(
    image_type: str,
    classes: list[str],
):
    """
    Load the actual dataset using a deterministic 80/20 split.

    The same seed is used for training and validation so that
    evaluation uses the same split as training.
    """

    data_dir = DATASETS_DIR / image_type

    if not data_dir.exists():
        raise SystemExit(
            f"Dataset folder not found: {data_dir}"
        )

    common = dict(
        labels="inferred",
        label_mode="categorical",
        class_names=classes,
        color_mode="rgb",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=42,
        validation_split=VALIDATION_SPLIT,
    )

    print()
    print(
        f"Dataset directory: {data_dir}"
    )

    train_ds = (
        tf.keras.utils.image_dataset_from_directory(
            data_dir,
            subset="training",
            **common,
        )
    )

    val_ds = (
        tf.keras.utils.image_dataset_from_directory(
            data_dir,
            subset="validation",
            **common,
        )
    )

    # Keep deterministic validation ordering.
    train_ds = train_ds.prefetch(
        tf.data.AUTOTUNE
    )

    val_ds = val_ds.prefetch(
        tf.data.AUTOTUNE
    )

    return train_ds, val_ds


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    image_type: str,
    classes: list[str],
):
    """
    Calculate moderated class weights.

    The raw sklearn-style balanced weights can be too aggressive
    for this dataset. Extremely large weights can cause the model
    to over-predict minority classes.

    We therefore use a square-root correction:

        moderated_weight = sqrt(raw_weight)

    This still gives minority classes additional importance
    without completely sacrificing the majority class.
    """

    data_dir = DATASETS_DIR / image_type

    counts = {}

    for index, name in enumerate(classes):

        folder = data_dir / name

        if not folder.exists():
            raise SystemExit(
                f"Class folder not found: {folder}"
            )

        counts[index] = len(
            [
                p
                for p in folder.glob("*")
                if p.is_file()
            ]
        )

    total = sum(
        counts.values()
    )

    num_classes = len(classes)

    if total == 0:
        raise SystemExit(
            "No images found in the dataset."
        )

    raw_weights = {}

    for index, count in counts.items():

        if count == 0:
            raise SystemExit(
                f"Class '{classes[index]}' "
                "contains no images."
            )

        raw_weights[index] = (
            total
            / (
                num_classes
                * count
            )
        )

    # --------------------------------------------------------
    # Moderate the weights.
    #
    # This is important for the very imbalanced skin dataset.
    # --------------------------------------------------------

    class_weights = {}

    for index in range(num_classes):

        weight = (
            raw_weights[index] ** 0.5
        )

        # Prevent extreme weighting.
        weight = max(
            0.70,
            min(weight, 3.0),
        )

        class_weights[index] = weight

    print()
    print(
        "Class distribution and moderated weights:"
    )
    print(
        "------------------------------------------"
    )

    for index, name in enumerate(classes):

        print(
            f"{name:>6}: "
            f"{counts[index]:>5} images "
            f"| raw={raw_weights[index]:.3f} "
            f"| used={class_weights[index]:.3f}"
        )

    print()

    return class_weights


# ============================================================
# MODEL
# ============================================================

def build_model(
    num_classes: int,
):
    """
    Build MobileNetV2 transfer-learning classifier.

    This configuration is intentionally conservative.

    Important differences from the previous model:

    1. Moderate augmentation instead of aggressive augmentation.
    2. Smaller classification head.
    3. Lower dropout.
    4. Label smoothing reduced.
    5. MobileNetV2 remains frozen initially.
    6. Fine-tuning happens in train().
    """

    print(
        "Creating MobileNetV2 backbone..."
    )

    base = (
        tf.keras.applications.MobileNetV2(
            input_shape=(
                *IMAGE_SIZE,
                3,
            ),
            include_top=False,
            weights="imagenet",
        )
    )

    # --------------------------------------------------------
    # Stage 1:
    # Freeze ImageNet backbone.
    # --------------------------------------------------------

    base.trainable = False

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    inputs = tf.keras.Input(
        shape=(
            *IMAGE_SIZE,
            3,
        ),
        name="image",
    )

    # ========================================================
    # DATA AUGMENTATION
    # ========================================================

    # Skin lesions do not need huge geometric distortion.
    # Excessive augmentation was hurting validation accuracy
    # in the previous experiment.

    x = tf.keras.layers.RandomFlip(
        mode="horizontal",
        name="random_flip",
    )(inputs)

    x = tf.keras.layers.RandomRotation(
        factor=0.04,
        name="random_rotation",
    )(x)

    x = tf.keras.layers.RandomZoom(
        height_factor=0.08,
        width_factor=0.08,
        name="random_zoom",
    )(x)

    x = tf.keras.layers.RandomTranslation(
        height_factor=0.03,
        width_factor=0.03,
        name="random_translation",
    )(x)

    x = tf.keras.layers.RandomContrast(
        factor=0.05,
        name="random_contrast",
    )(x)

    # ========================================================
    # MOBILENETV2 PREPROCESSING
    # ========================================================

    x = (
        tf.keras.applications
        .mobilenet_v2
        .preprocess_input(x)
    )

    # ========================================================
    # IMAGE NET FEATURE EXTRACTOR
    # ========================================================

    x = base(
        x,
        training=False,
    )

    # ========================================================
    # CLASSIFICATION HEAD
    # ========================================================

    x = (
        tf.keras.layers
        .GlobalAveragePooling2D(
            name="global_average_pooling"
        )(x)
    )

    x = tf.keras.layers.Dense(
        256,
        activation="relu",
        name="dense_256",
    )(x)

    x = tf.keras.layers.Dropout(
        0.25,
        name="dropout_25",
    )(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="MedVision_MobileNetV2",
    )

    # ========================================================
    # STAGE 1 COMPILATION
    # ========================================================

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE,
        ),
        loss=(
            tf.keras.losses
            .CategoricalCrossentropy(
                label_smoothing=0.02,
            )
        ),
        metrics=[
            "accuracy",
        ],
    )

    print(
        f"Model created with "
        f"{num_classes} output classes."
    )

    print(
        f"Total parameters: "
        f"{model.count_params():,}"
    )

    return model, base


# ============================================================
# IMAGE COUNTING
# ============================================================

def count_images(
    image_type: str,
    classes: list[str],
):
    """Count images in the actual dataset folders."""

    data_dir = DATASETS_DIR / image_type

    distribution = {}

    for name in classes:

        folder = data_dir / name

        distribution[name] = (
            len(
                [
                    p
                    for p in folder.glob("*")
                    if p.is_file()
                ]
            )
            if folder.exists()
            else 0
        )

    total = sum(
        distribution.values()
    )

    validation = int(
        total * VALIDATION_SPLIT
    )

    return {
        "total_images": total,
        "training_images": (
            total - validation
        ),
        "validation_images": validation,
        "class_distribution": distribution,
        "note": (
            "Counted from the actual dataset "
            "folders at training time."
        ),
    }


# ============================================================
# TRAINING
# ============================================================

def train(
    image_type: str,
    classes: list[str],
    model_file: str,
):
    """
    Train using two-stage transfer learning.

    Stage 1:
        Train classification head.

    Stage 2:
        Fine-tune the upper MobileNetV2 layers.
    """

    print()
    print("=" * 60)
    print(
        f"TRAINING MODEL: {image_type}"
    )
    print("=" * 60)
    print()

    # ========================================================
    # LOAD DATASET
    # ========================================================

    print(
        f"Loading {image_type} dataset..."
    )

    train_ds, val_ds = load_datasets(
        image_type,
        classes,
    )

    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    class_weights = (
        calculate_class_weights(
            image_type,
            classes,
        )
    )

    # ========================================================
    # BUILD MODEL
    # ========================================================

    print(
        "Building model..."
    )

    model, base = build_model(
        len(classes)
    )

    # ========================================================
    # STAGE 1
    # ========================================================

    print()
    print("=" * 60)
    print(
        "STAGE 1: TRAINING CLASSIFICATION HEAD"
    )
    print("=" * 60)
    print()

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # We monitor val_accuracy rather than val_loss.
    #
    # Your goal is classification accuracy.
    # --------------------------------------------------------

    callbacks_stage1 = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "skin_stage1_best.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy",
            mode="max",
            factor=0.5,
            patience=3,
            min_delta=0.002,
            min_lr=2e-6,
            verbose=1,
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=7,
            min_delta=0.002,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    # --------------------------------------------------------
    # Use a reasonable number of epochs.
    #
    # EPOCHS from config is respected, but we guarantee
    # enough opportunity for the head to learn.
    # --------------------------------------------------------

    stage1_epochs = max(
        int(EPOCHS),
        12,
    )

    print(
        f"Stage 1 maximum epochs: "
        f"{stage1_epochs}"
    )

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        class_weight=class_weights,
        callbacks=callbacks_stage1,
    )

    # ========================================================
    # STAGE 2
    # ========================================================

    print()
    print("=" * 60)
    print(
        "STAGE 2: FINE-TUNING MOBILENETV2"
    )
    print("=" * 60)
    print()

    # --------------------------------------------------------
    # Unfreeze MobileNetV2.
    # --------------------------------------------------------

    base.trainable = True

    # MobileNetV2 contains roughly 155 layers.
    #
    # Fine-tune approximately the final 50 layers.
    #
    # This is enough to adapt ImageNet features without
    # destroying the useful low-level representations.
    # --------------------------------------------------------

    fine_tune_layers = 50

    fine_tune_from = max(
        0,
        len(base.layers)
        - fine_tune_layers,
    )

    for layer in base.layers[
        :fine_tune_from
    ]:
        layer.trainable = False

    for layer in base.layers[
        fine_tune_from:
    ]:
        layer.trainable = True

    # --------------------------------------------------------
    # Freeze BatchNormalization.
    #
    # Important for relatively small / imbalanced datasets.
    # --------------------------------------------------------

    for layer in base.layers:

        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization,
        ):
            layer.trainable = False

    trainable_layers = sum(
        1
        for layer in base.layers
        if layer.trainable
    )

    print(
        f"MobileNetV2 total layers: "
        f"{len(base.layers)}"
    )

    print(
        f"Fine-tuning last "
        f"{len(base.layers) - fine_tune_from} "
        f"layers."
    )

    print(
        f"Trainable backbone layers: "
        f"{trainable_layers}"
    )

    # ========================================================
    # STAGE 2 COMPILATION
    # ========================================================

    # Much smaller LR for pretrained features.

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=3e-5,
        ),
        loss=(
            tf.keras.losses
            .CategoricalCrossentropy(
                label_smoothing=0.02,
            )
        ),
        metrics=[
            "accuracy",
        ],
    )

    # --------------------------------------------------------
    # Give fine-tuning enough time.
    # --------------------------------------------------------

    fine_tune_epochs = 20

    callbacks_stage2 = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / "skin_stage2_best.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy",
            mode="max",
            factor=0.5,
            patience=4,
            min_delta=0.001,
            min_lr=2e-7,
            verbose=1,
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=7,
            min_delta=0.001,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(
        f"Stage 2 maximum epochs: "
        f"{fine_tune_epochs}"
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=fine_tune_epochs,
        class_weight=class_weights,
        callbacks=callbacks_stage2,
    )

    # ========================================================
    # COMBINE TRAINING HISTORIES
    # ========================================================

    history = {}

    keys = set(
        history1.history.keys()
    ).union(
        history2.history.keys()
    )

    for key in keys:

        history[key] = (
            history1.history.get(
                key,
                [],
            )
            +
            history2.history.get(
                key,
                [],
            )
        )

    # ========================================================
    # FIND BEST VALIDATION ACCURACY
    # ========================================================

    val_accuracy = history.get(
        "val_accuracy",
        [],
    )

    if val_accuracy:

        best_epoch = (
            max(
                range(
                    len(val_accuracy)
                ),
                key=lambda i:
                val_accuracy[i],
            )
        )

        best_accuracy = (
            val_accuracy[
                best_epoch
            ]
        )

        print()
        print(
            "=" * 60
        )
        print(
            "BEST VALIDATION RESULT"
        )
        print(
            "=" * 60
        )

        print(
            f"Best epoch: "
            f"{best_epoch + 1}"
        )

        print(
            f"Best validation accuracy: "
            f"{best_accuracy:.4f}"
        )

        print(
            f"Best validation accuracy: "
            f"{best_accuracy * 100:.2f}%"
        )

        print()

    # ========================================================
    # SAVE MODEL
    # ========================================================

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        MODELS_DIR
        / model_file
    )

    print()
    print(
        "Saving trained model..."
    )

    model.save(
        model_path
    )

    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history_path = (
        OUTPUTS_DIR
        / f"{image_type}_history.json"
    )

    history_path.write_text(
        json.dumps(
            {
                key: [
                    float(value)
                    for value in values
                ]
                for key, values
                in history.items()
            },
            indent=2,
        )
    )

    # ========================================================
    # SAVE DATASET STATISTICS
    # ========================================================

    stats_path = (
        OUTPUTS_DIR
        / f"{image_type}_dataset_stats.json"
    )

    stats_path.write_text(
        json.dumps(
            count_images(
                image_type,
                classes,
            ),
            indent=2,
        )
    )

    # ========================================================
    # FINAL INFORMATION
    # ========================================================

    print()
    print("=" * 60)
    print(
        "TRAINING COMPLETE"
    )
    print("=" * 60)
    print()

    print(
        f"Saved model: "
        f"{model_path}"
    )

    print(
        f"Saved history: "
        f"{history_path}"
    )

    print(
        f"Saved dataset stats: "
        f"{stats_path}"
    )

    print()
    print(
        "Next step:"
    )

    print(
        f"python training/evaluate.py "
        f"{image_type}"
    )

    print()

