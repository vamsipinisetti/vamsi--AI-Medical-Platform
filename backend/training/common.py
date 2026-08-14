"""
Shared dataset and training helpers for MedVision AI.

This version uses a deterministic STRATIFIED file split.

Why this is important:
    image_dataset_from_directory(..., validation_split=0.2)
    splits the files based on directory/file ordering.

    For evaluation, that can accidentally produce a validation set
    containing only one class or an unbalanced distribution.

This implementation instead:

    1. Finds every image in every class directory.
    2. Groups files by class.
    3. Shuffles each class deterministically.
    4. Takes the same validation percentage from EVERY class.
    5. Creates TensorFlow datasets from explicit file paths.

Example:

    4 classes
    1400 images per class
    validation split = 20%

Produces:

    glioma       -> 1120 train / 280 validation
    meningioma   -> 1120 train / 280 validation
    notumor      -> 1120 train / 280 validation
    pituitary    -> 1120 train / 280 validation

Total:

    4480 training
    1120 validation
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


from app.config import (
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
# CONSTANTS
# ============================================================

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".webp",
}


# ============================================================
# RANDOM SEEDS
# ============================================================

def set_global_seed(
    seed: int = RANDOM_SEED,
) -> None:
    """
    Set deterministic random seeds.

    This keeps dataset splitting reproducible between runs.
    """

    random.seed(seed)

    np.random.seed(seed)

    tf.random.set_seed(seed)


# ============================================================
# IMAGE FILE DISCOVERY
# ============================================================

def is_image_file(
    path: Path,
) -> bool:
    """
    Return True when a path appears to be an image file.
    """

    return (
        path.is_file()
        and path.suffix.lower()
        in IMAGE_EXTENSIONS
    )


def get_class_files(
    image_type: str,
    classes: list[str],
) -> dict[str, list[Path]]:
    """
    Find all image files for every class.

    Returns:

        {
            "glioma": [
                Path(...),
                Path(...),
                ...
            ],
            "meningioma": [...],
            ...
        }
    """

    data_dir = DATASETS_DIR / image_type

    if not data_dir.exists():
        raise SystemExit(
            f"Dataset folder not found:\n"
            f"  {data_dir}"
        )

    if not data_dir.is_dir():
        raise SystemExit(
            f"Dataset path is not a directory:\n"
            f"  {data_dir}"
        )

    # --------------------------------------------------------
    # Verify expected class folders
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
            "\n"
            "Dataset class mismatch.\n"
            "\n"
            f"Expected folders:\n"
            f"  {classes}\n"
            "\n"
            f"Found folders:\n"
            f"  {actual_classes}\n"
            "\n"
            f"Dataset directory:\n"
            f"  {data_dir}\n"
        )

    # --------------------------------------------------------
    # Find images
    # --------------------------------------------------------

    class_files: dict[str, list[Path]] = {}

    for class_name in classes:

        class_dir = data_dir / class_name

        files = sorted(
            [
                path
                for path in class_dir.iterdir()
                if is_image_file(path)
            ],
            key=lambda path: path.name.lower(),
        )

        if len(files) == 0:
            raise SystemExit(
                f"Class '{class_name}' contains "
                f"no supported image files:\n"
                f"  {class_dir}"
            )

        class_files[class_name] = files

    return class_files


# ============================================================
# STRATIFIED FILE SPLIT
# ============================================================

def create_file_split(
    image_type: str,
    classes: list[str],
    validation_split: float = VALIDATION_SPLIT,
    seed: int = RANDOM_SEED,
):
    """
    Create a deterministic stratified train/validation split.

    Every class receives its own validation subset.

    This is the critical difference from simply using:

        validation_split=0.2

    with image_dataset_from_directory.

    Parameters
    ----------
    image_type:
        Dataset name, e.g. "brain".

    classes:
        Ordered class names.

    validation_split:
        Fraction of each class used for validation.

    seed:
        Random seed.

    Returns
    -------
    train_paths:
        List of training image paths.

    train_labels:
        Integer class labels.

    val_paths:
        List of validation image paths.

    val_labels:
        Integer class labels.
    """

    if not 0.0 < validation_split < 1.0:
        raise ValueError(
            "validation_split must be between 0 and 1."
        )

    set_global_seed(seed)

    class_files = get_class_files(
        image_type,
        classes,
    )

    print()
    print(
        "Creating deterministic stratified split..."
    )
    print(
        "------------------------------------------"
    )

    train_paths: list[str] = []
    train_labels: list[int] = []

    val_paths: list[str] = []
    val_labels: list[int] = []

    # --------------------------------------------------------
    # Process every class independently
    # --------------------------------------------------------

    for class_index, class_name in enumerate(classes):

        files = list(
            class_files[class_name]
        )

        # ----------------------------------------------------
        # Deterministic per-class shuffle
        # ----------------------------------------------------

        rng = random.Random(
            seed + class_index
        )

        rng.shuffle(files)

        total = len(files)

        # ----------------------------------------------------
        # Determine validation count
        # ----------------------------------------------------

        validation_count = int(
            round(
                total
                * validation_split
            )
        )

        # Always guarantee a useful split.
        if total >= 2:
            validation_count = max(
                1,
                min(
                    validation_count,
                    total - 1,
                ),
            )

        # ----------------------------------------------------
        # Split
        # ----------------------------------------------------

        validation_files = files[
            :validation_count
        ]

        training_files = files[
            validation_count:
        ]

        # ----------------------------------------------------
        # Add validation files
        # ----------------------------------------------------

        for path in validation_files:

            val_paths.append(
                str(path)
            )

            val_labels.append(
                class_index
            )

        # ----------------------------------------------------
        # Add training files
        # ----------------------------------------------------

        for path in training_files:

            train_paths.append(
                str(path)
            )

            train_labels.append(
                class_index
            )

        # ----------------------------------------------------
        # Print class distribution
        # ----------------------------------------------------

        print(
            f"{class_name:>12}: "
            f"total={total:5d} | "
            f"train={len(training_files):5d} | "
            f"validation={len(validation_files):4d}"
        )

    # ========================================================
    # Final deterministic ordering
    # ========================================================

    # Keep class grouping deterministic.
    #
    # We deliberately do NOT randomly reorder the validation
    # set here. Evaluation requires a stable relationship
    # between file paths and labels.

    print()
    print(
        f"Training samples:   "
        f"{len(train_paths)}"
    )

    print(
        f"Validation samples: "
        f"{len(val_paths)}"
    )

    # ========================================================
    # Sanity checks
    # ========================================================

    if len(train_paths) != len(train_labels):
        raise RuntimeError(
            "Training path/label count mismatch."
        )

    if len(val_paths) != len(val_labels):
        raise RuntimeError(
            "Validation path/label count mismatch."
        )

    if len(train_paths) == 0:
        raise RuntimeError(
            "Training split contains zero images."
        )

    if len(val_paths) == 0:
        raise RuntimeError(
            "Validation split contains zero images."
        )

    # --------------------------------------------------------
    # Check validation distribution
    # --------------------------------------------------------

    print()
    print(
        "Validation class distribution:"
    )
    print(
        "------------------------------"
    )

    for index, class_name in enumerate(classes):

        count = sum(
            1
            for label in val_labels
            if label == index
        )

        print(
            f"{class_name:>12}: {count}"
        )

    return (
        train_paths,
        train_labels,
        val_paths,
        val_labels,
    )


# ============================================================
# IMAGE DECODING
# ============================================================

def load_image(
    path,
    label,
):
    """
    Read and preprocess one image.

    The model itself also contains MobileNetV2 preprocessing,
    so this function only:

        1. reads the file
        2. decodes RGB
        3. resizes to IMAGE_SIZE
        4. converts to float32

    Returns:
        image, one-hot label
    """

    image = tf.io.read_file(
        path
    )

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False,
    )

    image.set_shape(
        [
            None,
            None,
            3,
        ]
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method=(
            tf.image.ResizeMethod.BILINEAR
        ),
    )

    image = tf.cast(
        image,
        tf.float32,
    )

    # --------------------------------------------------------
    # Convert integer label to categorical label.
    # --------------------------------------------------------

    label = tf.cast(
        label,
        tf.int32,
    )

    label = tf.one_hot(
        label,
        depth=tf.constant(
            100,
            dtype=tf.int32,
        ),
    )

    # --------------------------------------------------------
    # The one-hot depth above cannot be dynamic for a normal
    # TensorFlow dataset. This function is therefore wrapped
    # by make_dataset(), which replaces the label conversion
    # with a fixed class count.
    # --------------------------------------------------------

    return image, label


# ============================================================
# DATASET CREATION
# ============================================================

def make_dataset(
    paths: list[str],
    labels: list[int],
    num_classes: int,
    training: bool = False,
    batch_size: int = BATCH_SIZE,
):
    """
    Create a tf.data.Dataset from explicit file paths.

    This function is used by BOTH training and evaluation so
    that both use exactly the same file split.

    Parameters
    ----------
    paths:
        Image paths.

    labels:
        Integer class labels.

    num_classes:
        Number of classes.

    training:
        If True, the dataset is shuffled.

    batch_size:
        TensorFlow batch size.
    """

    if len(paths) != len(labels):
        raise ValueError(
            "paths and labels must have "
            "the same length."
        )

    # --------------------------------------------------------
    # Convert to NumPy arrays
    # --------------------------------------------------------

    path_array = np.asarray(
        paths,
        dtype=str,
    )

    label_array = np.asarray(
        labels,
        dtype=np.int32,
    )

    # --------------------------------------------------------
    # Create base dataset
    # --------------------------------------------------------

    ds = tf.data.Dataset.from_tensor_slices(
        (
            path_array,
            label_array,
        )
    )

    # --------------------------------------------------------
    # Shuffle ONLY training data
    # --------------------------------------------------------

    if training:

        ds = ds.shuffle(
            buffer_size=max(
                len(paths),
                1,
            ),
            seed=RANDOM_SEED,
            reshuffle_each_iteration=True,
        )

    # --------------------------------------------------------
    # Decode image
    # --------------------------------------------------------

    def process(
        path,
        label,
    ):

        image = tf.io.read_file(
            path
        )

        image = tf.image.decode_image(
            image,
            channels=3,
            expand_animations=False,
        )

        image.set_shape(
            [
                None,
                None,
                3,
            ]
        )

        image = tf.image.resize(
            image,
            IMAGE_SIZE,
            method=(
                tf.image.ResizeMethod.BILINEAR
            ),
        )

        image = tf.cast(
            image,
            tf.float32,
        )

        label = tf.one_hot(
            label,
            depth=num_classes,
            dtype=tf.float32,
        )

        return image, label

    ds = ds.map(
        process,
        num_parallel_calls=(
            tf.data.AUTOTUNE
        ),
    )

    ds = ds.batch(
        batch_size,
        drop_remainder=False,
    )

    ds = ds.prefetch(
        tf.data.AUTOTUNE
    )

    return ds


# ============================================================
# LOAD DATASETS
# ============================================================

def load_datasets(
    image_type: str,
    classes: list[str],
):
    """
    Load deterministic stratified training and validation
    datasets.

    This function preserves the API used by the training code.

    Returns:
        train_ds
        val_ds
    """

    (
        train_paths,
        train_labels,
        val_paths,
        val_labels,
    ) = create_file_split(
        image_type,
        classes,
    )

    train_ds = make_dataset(
        train_paths,
        train_labels,
        num_classes=len(classes),
        training=True,
    )

    val_ds = make_dataset(
        val_paths,
        val_labels,
        num_classes=len(classes),
        training=False,
    )

    return (
        train_ds,
        val_ds,
    )


# ============================================================
# LOAD DATASETS + FILE INFORMATION
# ============================================================

def load_datasets_with_files(
    image_type: str,
    classes: list[str],
):
    """
    Same as load_datasets(), but also returns the actual file
    paths and integer labels.

    Useful for evaluation, confusion matrices, debugging,
    and per-file prediction analysis.
    """

    (
        train_paths,
        train_labels,
        val_paths,
        val_labels,
    ) = create_file_split(
        image_type,
        classes,
    )

    train_ds = make_dataset(
        train_paths,
        train_labels,
        num_classes=len(classes),
        training=True,
    )

    val_ds = make_dataset(
        val_paths,
        val_labels,
        num_classes=len(classes),
        training=False,
    )

    return (
        train_ds,
        val_ds,
        train_paths,
        train_labels,
        val_paths,
        val_labels,
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(
    image_type: str,
    classes: list[str],
):
    """
    Calculate moderated class weights.

    The square-root transformation prevents very large weights
    when one class is substantially smaller than another.
    """

    class_files = get_class_files(
        image_type,
        classes,
    )

    counts = {}

    for index, class_name in enumerate(classes):

        counts[index] = len(
            class_files[class_name]
        )

    total = sum(
        counts.values()
    )

    num_classes = len(classes)

    if total == 0:
        raise SystemExit(
            "No images found in dataset."
        )

    raw_weights = {}

    for index, count in counts.items():

        if count <= 0:
            raise SystemExit(
                f"Class '{classes[index]}' "
                f"contains no images."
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
            raw_weights[index]
            ** 0.5
        )

        weight = max(
            0.70,
            min(
                weight,
                3.0,
            ),
        )

        class_weights[index] = float(
            weight
        )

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
# IMAGE COUNTING
# ============================================================

def count_images(
    image_type: str,
    classes: list[str],
):
    """
    Count all images in every class.
    """

    class_files = get_class_files(
        image_type,
        classes,
    )

    distribution = {
        class_name: len(
            class_files[class_name]
        )
        for class_name in classes
    }

    total = sum(
        distribution.values()
    )

    validation_counts = {}

    training_counts = {}

    for class_name in classes:

        count = distribution[
            class_name
        ]

        validation_count = int(
            round(
                count
                * VALIDATION_SPLIT
            )
        )

        validation_count = max(
            1,
            min(
                validation_count,
                count - 1,
            ),
        )

        validation_counts[
            class_name
        ] = validation_count

        training_counts[
            class_name
        ] = (
            count
            - validation_count
        )

    return {
        "total_images": total,

        "training_images": sum(
            training_counts.values()
        ),

        "validation_images": sum(
            validation_counts.values()
        ),

        "class_distribution": distribution,

        "training_class_distribution":
            training_counts,

        "validation_class_distribution":
            validation_counts,

        "classes": classes,

        "validation_split":
            VALIDATION_SPLIT,

        "seed":
            RANDOM_SEED,

        "split_strategy":
            "deterministic_stratified",
    }


# ============================================================
# MODEL
# ============================================================

def build_model(
    num_classes: int,
):
    """
    Build MobileNetV2 transfer-learning classifier.

    Stage 1:
        ImageNet backbone frozen.

    Stage 2:
        Upper MobileNetV2 layers unfrozen.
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
    # Stage 1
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
    # BACKBONE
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
    # STAGE 1 COMPILE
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

    return (
        model,
        base,
    )


# ============================================================
# TRAINING
# ============================================================

def train(
    image_type: str,
    classes: list[str],
    model_file: str,
):
    """
    Two-stage transfer-learning training.

    Stage 1:
        Train classification head.

    Stage 2:
        Fine-tune upper MobileNetV2 layers.

    The best validation checkpoint from either stage is
    restored before the final model is saved.
    """

    print()
    print("=" * 70)
    print(
        f"TRAINING MODEL: {image_type}"
    )
    print("=" * 70)
    print()

    # ========================================================
    # LOAD DATA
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
    # DIRECTORIES
    # ========================================================

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # CHECKPOINTS
    # ========================================================

    stage1_checkpoint = (
        MODELS_DIR
        / f"{image_type}_stage1_best.keras"
    )

    stage2_checkpoint = (
        MODELS_DIR
        / f"{image_type}_stage2_best.keras"
    )

    # ========================================================
    # STAGE 1
    # ========================================================

    print()
    print("=" * 70)
    print(
        "STAGE 1: TRAINING CLASSIFICATION HEAD"
    )
    print("=" * 70)
    print()

    callbacks_stage1 = [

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
    # STAGE 1 BEST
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
    print("=" * 70)
    print(
        "STAGE 2: FINE-TUNING MOBILENETV2"
    )
    print("=" * 70)
    print()

    base.trainable = True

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
    # Freeze BatchNormalization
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
    # COMPILE STAGE 2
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
    # STAGE 2 BEST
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
    # SELECT BEST CHECKPOINT
    # ========================================================

    print()
    print("=" * 70)
    print(
        "SELECTING BEST MODEL CHECKPOINT"
    )
    print("=" * 70)
    print()

    if (
        stage2_checkpoint.exists()
        and (
            stage2_best_accuracy
            >= stage1_best_accuracy
        )
    ):

        best_checkpoint = (
            stage2_checkpoint
        )

        best_accuracy = (
            stage2_best_accuracy
        )

        best_stage = "Stage 2"

        best_epoch = (
            stage2_best_epoch
        )

    elif stage1_checkpoint.exists():

        best_checkpoint = (
            stage1_checkpoint
        )

        best_accuracy = (
            stage1_best_accuracy
        )

        best_stage = "Stage 1"

        best_epoch = (
            stage1_best_epoch
        )

    else:

        best_checkpoint = None

        best_accuracy = max(
            stage1_best_accuracy,
            stage2_best_accuracy,
        )

        best_stage = (
            "Current model"
        )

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

    # ========================================================
    # RESTORE BEST
    # ========================================================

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

        print(
            "Restoring best checkpoint..."
        )

        model = (
            tf.keras.models.load_model(
                best_checkpoint
            )
        )

        print(
            "Best checkpoint restored successfully."
        )

    else:

        print(
            "WARNING: No checkpoint found."
        )

        print(
            "Using current model."
        )

    # ========================================================
    # COMBINE HISTORIES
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

    model.save(
        str(model_path)
    )

    print(
        "Best model saved to:"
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
                for key, values
                in history.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # SAVE DATASET STATS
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

        "image_type":
            image_type,

        "classes":
            classes,

        "model_file":
            str(model_path),

        "stage1_best_accuracy":
            float(
                stage1_best_accuracy
            ),

        "stage1_best_epoch":
            int(
                stage1_best_epoch
            ),

        "stage2_best_accuracy":
            float(
                stage2_best_accuracy
            ),

        "stage2_best_epoch":
            int(
                stage2_best_epoch
            ),

        "overall_best_accuracy":
            float(
                best_accuracy
            ),

        "overall_best_stage":
            best_stage,

        "overall_best_epoch":
            int(
                best_epoch
            ),

        "best_checkpoint":
            (
                str(best_checkpoint)
                if best_checkpoint is not None
                else None
            ),

        "validation_split":
            VALIDATION_SPLIT,

        "split_strategy":
            "deterministic_stratified",

        "random_seed":
            RANDOM_SEED,
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print()
    print("=" * 70)
    print(
        "TRAINING COMPLETE"
    )
    print("=" * 70)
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
        "Saved model:"
    )

    print(
        f"  {model_path}"
    )

    print(
        "Saved history:"
    )

    print(
        f"  {history_path}"
    )

    print(
        "Saved dataset stats:"
    )

    print(
        f"  {stats_path}"
    )

    print(
        "Saved training summary:"
    )

    print(
        f"  {summary_path}"
    )

    print()