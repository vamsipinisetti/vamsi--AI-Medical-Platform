"""
Evaluate a trained MedVision AI model.

Evaluation uses the exact same deterministic stratified splitting
strategy as training.

This guarantees that every class is represented in the validation
set and prevents the accidental "1120 pituitary images only"
evaluation problem.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parent
    .parent
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(
        str(PROJECT_ROOT)
    )


# ============================================================
# PROJECT IMPORTS
# ============================================================

from app.config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    TASKS,
)

from common import (
    create_file_split,
    make_dataset,
)


# ============================================================
# EVALUATION
# ============================================================

def main(
    image_type: str,
):
    """
    Evaluate the requested model.
    """

    # ========================================================
    # TASK
    # ========================================================

    if image_type not in TASKS:

        raise SystemExit(
            f"Unknown image type: "
            f"{image_type}\n\n"
            f"Available tasks:\n"
            f"  {', '.join(TASKS.keys())}"
        )

    task = TASKS[
        image_type
    ]

    classes = task[
        "classes"
    ]

    model_file = (
        MODELS_DIR
        / task["model_file"]
    )

    # ========================================================
    # MODEL CHECK
    # ========================================================

    if not model_file.exists():

        raise SystemExit(
            "\nModel not found.\n\n"
            f"Expected:\n"
            f"  {model_file}\n\n"
            "Train the model first."
        )

    print(
        f"Evaluating {image_type} model..."
    )

    print()

    # ========================================================
    # CREATE STRATIFIED SPLIT
    # ========================================================

    (
        train_paths,
        train_labels,
        val_paths,
        val_labels,
    ) = create_file_split(
        image_type,
        classes,
    )

    # ========================================================
    # DISPLAY SPLIT
    # ========================================================

    print()

    print(
        f"Training samples:   "
        f"{len(train_paths)}"
    )

    print(
        f"Validation samples: "
        f"{len(val_paths)}"
    )

    print()

    print(
        "Validation class distribution:"
    )

    print(
        "------------------------------"
    )

    for index, class_name in enumerate(
        classes
    ):

        count = sum(
            1
            for label in val_labels
            if label == index
        )

        print(
            f"{class_name:>12}: "
            f"{count}"
        )

    # ========================================================
    # CREATE VALIDATION DATASET
    # ========================================================

    val_ds = make_dataset(
        val_paths,
        val_labels,
        num_classes=len(
            classes
        ),
        training=False,
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    print()

    print(
        "Loading model..."
    )

    model = (
        tf.keras.models.load_model(
            model_file
        )
    )

    # ========================================================
    # VERIFY OUTPUT SIZE
    # ========================================================

    output_shape = (
        model.output_shape
    )

    print()

    print(
        f"Model output shape: "
        f"{output_shape}"
    )

    expected_outputs = len(
        classes
    )

    if (
        output_shape[-1]
        != expected_outputs
    ):

        raise SystemExit(
            "\nMODEL/DATASET CLASS MISMATCH\n\n"
            f"Dataset classes: "
            f"{classes}\n"
            f"Expected outputs: "
            f"{expected_outputs}\n"
            f"Model outputs: "
            f"{output_shape[-1]}\n\n"
            "This model was not trained for "
            "the current class configuration."
        )

    # ========================================================
    # PREDICTIONS
    # ========================================================

    print()

    print(
        "Running predictions..."
    )

    y_prob = model.predict(
        val_ds,
        verbose=1,
    )

    y_prob = np.asarray(
        y_prob
    )

    # ========================================================
    # VALIDATE PREDICTION SHAPE
    # ========================================================

    print()

    print(
        f"Prediction shape: "
        f"{y_prob.shape}"
    )

    y_true = np.asarray(
        val_labels,
        dtype=np.int64,
    )

    print(
        f"True labels: "
        f"{len(y_true)}"
    )

    if (
        len(y_prob)
        != len(y_true)
    ):

        raise RuntimeError(
            "\nPrediction/label count mismatch.\n\n"
            f"Predictions: "
            f"{len(y_prob)}\n"
            f"Labels: "
            f"{len(y_true)}"
        )

    # ========================================================
    # PREDICTED CLASS
    # ========================================================

    y_pred = np.argmax(
        y_prob,
        axis=1,
    )

    # ========================================================
    # DISTRIBUTIONS
    # ========================================================

    print()

    print(
        "Prediction distribution:"
    )

    print(
        "------------------------"
    )

    for index, class_name in enumerate(
        classes
    ):

        count = int(
            np.sum(
                y_pred == index
            )
        )

        print(
            f"{class_name:>12}: "
            f"{count}"
        )

    print()

    print(
        "True label distribution:"
    )

    print(
        "------------------------"
    )

    for index, class_name in enumerate(
        classes
    ):

        count = int(
            np.sum(
                y_true == index
            )
        )

        print(
            f"{class_name:>12}: "
            f"{count}"
        )

    # ========================================================
    # OVERALL METRICS
    # ========================================================

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        labels=list(
            range(len(classes))
        ),
        average="weighted",
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=list(
            range(len(classes))
        ),
        average="weighted",
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=list(
            range(len(classes))
        ),
        average="weighted",
        zero_division=0,
    )

    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(
            range(len(classes))
        ),
    )

    # ========================================================
    # PER CLASS METRICS
    # ========================================================

    precision_per_class = (
        precision_score(
            y_true,
            y_pred,
            labels=list(
                range(len(classes))
            ),
            average=None,
            zero_division=0,
        )
    )

    recall_per_class = (
        recall_score(
            y_true,
            y_pred,
            labels=list(
                range(len(classes))
            ),
            average=None,
            zero_division=0,
        )
    )

    f1_per_class = (
        f1_score(
            y_true,
            y_pred,
            labels=list(
                range(len(classes))
            ),
            average=None,
            zero_division=0,
        )
    )

    # ========================================================
    # AUC
    # ========================================================

    auc = None

    try:

        y_true_one_hot = (
            tf.keras.utils
            .to_categorical(
                y_true,
                num_classes=len(
                    classes
                ),
            )
        )

        auc = roc_auc_score(
            y_true_one_hot,
            y_prob,
            multi_class="ovr",
            average="weighted",
        )

        auc = float(
            auc
        )

    except Exception as exc:

        print()

        print(
            f"Could not calculate AUC: "
            f"{exc}"
        )

        auc = None

    # ========================================================
    # BUILD METRICS
    # ========================================================

    metrics = {

        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1_score":
            float(f1),

        "confusion_matrix":
            cm.tolist(),

        "classes":
            classes,

        "samples_evaluated":
            int(len(y_true)),

        "per_class":
            {},

        "auc":
            auc,

        "model_file":
            str(model_file),

        "validation_split_strategy":
            "deterministic_stratified",

        "validation_seed":
            42,
    }

    # ========================================================
    # PER CLASS RESULTS
    # ========================================================

    for index, class_name in enumerate(
        classes
    ):

        support = int(
            np.sum(
                y_true == index
            )
        )

        metrics[
            "per_class"
        ][
            class_name
        ] = {

            "precision":
                float(
                    precision_per_class[
                        index
                    ]
                ),

            "recall":
                float(
                    recall_per_class[
                        index
                    ]
                ),

            "f1_score":
                float(
                    f1_per_class[
                        index
                    ]
                ),

            "support":
                support,
        }

    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print()

    print(
        "=" * 60
    )

    print(
        "EVALUATION RESULTS"
    )

    print(
        "=" * 60
    )

    print()

    print(
        json.dumps(
            metrics,
            indent=2,
        )
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    OUTPUTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_path = (
        OUTPUTS_DIR
        / f"{image_type}_metrics.json"
    )

    metrics_path.write_text(
        json.dumps(
            metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()

    print(
        f"Metrics saved to: "
        f"{metrics_path}"
    )


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    if (
        len(sys.argv) != 2
        or sys.argv[1] not in TASKS
    ):

        raise SystemExit(
            "\nUsage:\n"
            "  python training/evaluate.py brain\n"
            "  python training/evaluate.py chest\n"
            "  python training/evaluate.py skin\n"
        )

    main(
        sys.argv[1]
    )