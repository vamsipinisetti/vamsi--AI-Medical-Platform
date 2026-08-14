"""Shared training helpers for MedVision AI.

Training strategy:
    Stage 1 -> train classification head
    Stage 2 -> fine-tune upper MobileNetV2 layers

Important:
    The best validation checkpoint from Stage 1 and Stage 2 is tracked.
    Before the final model is saved, the overall best checkpoint is loaded
    so that <image_type>_model.keras contains the best validation model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import tensorflow as tf


# ============================================================
# PROJECT PATH
# ============================================================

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
    Load the dataset using a deterministic 80/20 split.

    Expected structure:

        backend/
            datasets/
                <image_type>/
                    class_1/
                    class_2/
                    ...

    The folder names must exactly match `classes`.
    """

    data_dir = DATASETS_DIR / image_type

    if not data_dir.exists():
        raise SystemExit(
            f"Dataset folder not found: {data_dir}"
        )

    # --------------------------------------------------------
    # Verify class folders
    # --------------------------------------------------------

    actual_classes = sorted(
        [
            folder.name
            for folder in data_dir.iterdir()
            if folder.is_dir()
        ]
    )

    expected_classes = sorted(classes)

    if actual_classes != expected_classes:
        raise SystemExit(
            "\nDataset class mismatch.\n\n"
            f"Expected folders:\n"
            f"  {classes}\n\n"
            f"Found folders:\n"
            f"  {actual_classes}\n\n"
            f"Dataset directory:\n"
            f"  {data_dir}\n"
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

    # --------------------------------------------------------
    # Performance
    # --------------------------------------------------------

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

    This prevents very large class weights from destabilizing
    training when the dataset is imbalanced.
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

    class_weights = {}

    for index in range(num_classes):

        weight = (
            raw_weights[index] ** 0.5
        )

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
            f"{name:>12}: "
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
    # Stage 1: freeze ImageNet backbone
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
    """Count images in the dataset folders."""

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
        "classes": classes,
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
        Fine-tune upper MobileNetV2 layers.

    The best validation checkpoint across BOTH stages is
    restored before the final .keras model is saved.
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
    # CHECKPOINT PATHS
    # ========================================================

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stage1_checkpoint = (
        MODELS_DIR
        / f"{image_type}_stage1_best.h5"
    )

    stage2_checkpoint = (
        MODELS_DIR
        / f"{image_type}_stage2_best.h5"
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

    callbacks_stage1 = [

        # H5 is intentionally used for checkpoints.
        # This avoids the Keras native .keras checkpoint
        # "options" compatibility problem.
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                stage1_checkpoint
            ),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=False,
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
    # RECORD STAGE 1 BEST
    # ========================================================

    stage1_val_accuracy = (
        history1.history.get(
            "val_accuracy",
            [],
        )
    )

    stage1_best_accuracy = (
        max(stage1_val_accuracy)
        if stage1_val_accuracy
        else 0.0
    )

    stage1_best_epoch = (
        stage1_val_accuracy.index(
            stage1_best_accuracy
        ) + 1
        if stage1_val_accuracy
        else 0
    )

    print()
    print(
        f"Stage 1 best validation accuracy: "
        f"{stage1_best_accuracy * 100:.2f}%"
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

    base.trainable = True

    fine_tune_layers = 50

    fine_tune_from = max(
        0,
        len(base.layers)
        - fine_tune_layers,
    )

    # Freeze lower layers.

    for layer in base.layers[
        :fine_tune_from
    ]:
        layer.trainable = False

    # Enable upper layers.

    for layer in base.layers[
        fine_tune_from:
    ]:
        layer.trainable = True

    # --------------------------------------------------------
    # Freeze BatchNormalization layers.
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

    fine_tune_epochs = 20

    callbacks_stage2 = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(
                stage2_checkpoint
            ),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=False,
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
    # RECORD STAGE 2 BEST
    # ========================================================

    stage2_val_accuracy = (
        history2.history.get(
            "val_accuracy",
            [],
        )
    )

    stage2_best_accuracy = (
        max(stage2_val_accuracy)
        if stage2_val_accuracy
        else 0.0
    )

    stage2_best_epoch = (
        stage2_val_accuracy.index(
            stage2_best_accuracy
        ) + 1
        if stage2_val_accuracy
        else 0
    )

    print()
    print(
        f"Stage 2 best validation accuracy: "
        f"{stage2_best_accuracy * 100:.2f}%"
    )

    # ========================================================
    # DETERMINE OVERALL BEST CHECKPOINT
    # ========================================================

    print()
    print("=" * 60)
    print(
        "SELECTING BEST MODEL CHECKPOINT"
    )
    print("=" * 60)
    print()

    if (
        stage2_checkpoint.exists()
        and stage2_best_accuracy >= stage1_best_accuracy
    ):
        best_checkpoint = stage2_checkpoint
        best_accuracy = stage2_best_accuracy
        best_stage = "Stage 2"
        best_epoch = stage2_best_epoch

    elif stage1_checkpoint.exists():

        best_checkpoint = stage1_checkpoint
        best_accuracy = stage1_best_accuracy
        best_stage = "Stage 1"
        best_epoch = stage1_best_epoch

    else:
        # This should only happen if no checkpoint was created.
        best_checkpoint = None
        best_accuracy = max(
            stage1_best_accuracy,
            stage2_best_accuracy,
        )
        best_stage = "Current model"
        best_epoch = 0

    print(
        f"Stage 1 best: "
        f"{stage1_best_accuracy * 100:.2f}%"
    )

    print(
        f"Stage 2 best: "
        f"{stage2_best_accuracy * 100:.2f}%"
    )

    print()

    if best_checkpoint is not None:

        print(
            f"Selected checkpoint: "
            f"{best_checkpoint.name}"
        )

        print(
            f"Selected stage: "
            f"{best_stage}"
        )

        print(
            f"Selected validation accuracy: "
            f"{best_accuracy * 100:.2f}%"
        )

        print()

        # ----------------------------------------------------
        # CRITICAL:
        # Restore the actual best checkpoint.
        # ----------------------------------------------------

        print(
            "Restoring best checkpoint..."
        )

        model = tf.keras.models.load_model(
            best_checkpoint
        )

        print(
            "Best checkpoint restored successfully."
        )

    else:

        print(
            "WARNING: No checkpoint found."
        )

        print(
            "Using current model weights."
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
    # BEST VALIDATION RESULT
    # ========================================================

    val_accuracy = history.get(
        "val_accuracy",
        [],
    )

    if val_accuracy:

        best_history_epoch = max(
            range(
                len(val_accuracy)
            ),
            key=lambda i:
            val_accuracy[i],
        )

        best_history_accuracy = (
            val_accuracy[
                best_history_epoch
            ]
        )

        print()
        print("=" * 60)
        print(
            "BEST VALIDATION RESULT"
        )
        print("=" * 60)

        print(
            f"Best epoch in combined history: "
            f"{best_history_epoch + 1}"
        )

        print(
            f"Best validation accuracy: "
            f"{best_history_accuracy:.4f}"
        )

        print(
            f"Best validation accuracy: "
            f"{best_history_accuracy * 100:.2f}%"
        )

        print()

    # ========================================================
    # SAVE FINAL MODEL
    # ========================================================

    model_path = (
        MODELS_DIR
        / model_file
    )

    print()
    print(
        "Saving BEST trained model..."
    )

    # Final model remains in native Keras format.
    # Checkpoints are H5 only; final model is .keras.
    model.save(
        str(model_path)
    )

    print(
        f"Best model saved to:"
    )

    print(
        f"  {model_path}"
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
                for key, values in
                history.items()
            },
            indent=2,
        ),
        encoding="utf-8",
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
        ),
        encoding="utf-8",
    )

    # ========================================================
    # SAVE TRAINING SUMMARY
    # ========================================================

    summary_path = (
        OUTPUTS_DIR
        / f"{image_type}_training_summary.json"
    )

    summary = {
        "image_type": image_type,
        "classes": classes,
        "model_file": str(model_path),
        "stage1_best_accuracy": float(
            stage1_best_accuracy
        ),
        "stage1_best_epoch": int(
            stage1_best_epoch
        ),
        "stage2_best_accuracy": float(
            stage2_best_accuracy
        ),
        "stage2_best_epoch": int(
            stage2_best_epoch
        ),
        "overall_best_accuracy": float(
            best_accuracy
        ),
        "overall_best_stage": best_stage,
        "overall_best_epoch": int(
            best_epoch
        ),
        "best_checkpoint": (
            str(best_checkpoint)
            if best_checkpoint is not None
            else None
        ),
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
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
        f"Best stage: "
        f"{best_stage}"
    )

    print(
        f"Best validation accuracy: "
        f"{best_accuracy * 100:.2f}%"
    )

    print()

    print(
        f"Saved model:"
    )

    print(
        f"  {model_path}"
    )

    print(
        f"Saved history:"
    )

    print(
        f"  {history_path}"
    )

    print(
        f"Saved dataset stats:"
    )

    print(
        f"  {stats_path}"
    )

    print(
        f"Saved training summary:"
    )

    print(
        f"  {summary_path}"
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