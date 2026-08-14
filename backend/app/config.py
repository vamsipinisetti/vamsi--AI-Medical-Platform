"""Simple central configuration for MedVision AI."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# ---- Folders -------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent  # backend/

MODELS_DIR = BASE_DIR / "models"
DATASETS_DIR = BASE_DIR / "datasets"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
GRADCAM_DIR = OUTPUTS_DIR / "gradcam"
DB_PATH = BASE_DIR / "medvision.db"


for folder in (
    MODELS_DIR,
    DATASETS_DIR,
    UPLOADS_DIR,
    GRADCAM_DIR,
):
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )


# ---- Training / inference settings ---------------------------------------

IMAGE_SIZE = (224, 224)

COLOR_MODE = "rgb"

BATCH_SIZE = 32

EPOCHS = 10

OPTIMIZER = "Adam"

LEARNING_RATE = 1e-4

LOSS = "categorical_crossentropy"

PREPROCESSING = (
    "tensorflow.keras.applications.mobilenet_v2.preprocess_input"
)

AUGMENTATION = (
    "RandomFlip(horizontal), "
    "RandomRotation(0.05), "
    "RandomZoom(0.1)"
)

VALIDATION_SPLIT = 0.2


LOW_CONFIDENCE_THRESHOLD = float(
    os.getenv(
        "LOW_CONFIDENCE_THRESHOLD",
        "0.70",
    )
)


# ---- The three tasks -----------------------------------------------------

# Class lists correspond to the model output order.


TASKS = {

    # ============================================================
    # CHEST
    # ============================================================

    "chest": {
        "key": "chest",

        "label": "Chest X-Ray",

        "task": "Pneumonia Classification",

        "classes": [
            "NORMAL",
            "PNEUMONIA",
        ],

        "model_file": "chest_model.keras",

        "dataset_name": (
            "Chest X-Ray Images (Pneumonia)"
        ),

        "dataset_source": "Kaggle",

        "dataset_url": (
            "https://www.kaggle.com/datasets/"
            "paultimothymooney/chest-xray-pneumonia"
        ),

        "original_classes": [
            "NORMAL",
            "PNEUMONIA",
        ],

        "class_mapping": (
            "No mapping. Original dataset folders "
            "are used directly."
        ),
    },


    # ============================================================
    # SKIN
    # ============================================================

    "skin": {
        "key": "skin",

        "label": "Skin Lesion",

        "task": (
            "Skin Lesion Classification (7-class)"
        ),

        "classes": [
            "akiec",
            "bcc",
            "bkl",
            "df",
            "mel",
            "nv",
            "vasc",
        ],

        "model_file": "skin_model.keras",

        "dataset_name": (
            "HAM10000 (Skin Cancer MNIST)"
        ),

        "dataset_source": "Kaggle",

        "dataset_url": (
            "https://www.kaggle.com/datasets/"
            "kmader/skin-cancer-mnist-ham10000"
        ),

        "original_classes": [
            "akiec",
            "bcc",
            "bkl",
            "df",
            "mel",
            "nv",
            "vasc",
        ],

        "class_mapping": (
            "No mapping. All 7 original HAM10000 "
            "classes are used directly."
        ),
    },


    # ============================================================
    # BRAIN MRI — 4 CLASS
    # ============================================================

    "brain": {
        "key": "brain",

        "label": "Brain MRI",

        "task": (
            "Brain Tumor Classification (4-class)"
        ),

        # IMPORTANT:
        # This order MUST match the trained model.
        #
        # 0 = glioma
        # 1 = meningioma
        # 2 = notumor
        # 3 = pituitary

        "classes": [
            "glioma",
            "meningioma",
            "notumor",
            "pituitary",
        ],

        # IMPORTANT:
        # brain_model.keras has a Keras compatibility problem
        # with the current TensorFlow/Keras environment.
        #
        # brain_model_compatible.keras was successfully loaded
        # with TensorFlow 2.13 / Keras 2.13.

        "model_file": "brain_model_compatible.keras",

        "dataset_name": (
            "Brain Tumor MRI Dataset (4-class)"
        ),

        "dataset_source": "Kaggle",

        "dataset_url": "",

        "original_classes": [
            "glioma",
            "meningioma",
            "notumor",
            "pituitary",
        ],

        "class_mapping": (
            "No mapping. Four original dataset "
            "classes are used directly."
        ),
    },
}


# ---- File settings -------------------------------------------------------

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


# ---- Optional OpenAI settings --------------------------------------------

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY",
    "",
)

OPENAI_MODEL = os.getenv(
    "OPENAI_MODEL",
    "gpt-4o-mini",
)


# ---- CORS ----------------------------------------------------------------

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8080",
]


# ---- Helper paths ---------------------------------------------------------


def model_path(image_type: str) -> Path:
    """Return the path to the trained model."""

    return (
        MODELS_DIR
        / TASKS[image_type]["model_file"]
    )


def metrics_path(image_type: str) -> Path:
    """Metrics JSON written by training/evaluate.py."""

    return (
        OUTPUTS_DIR
        / f"{image_type}_metrics.json"
    )


def dataset_stats_path(image_type: str) -> Path:
    """Dataset statistics JSON written by the training scripts."""

    return (
        OUTPUTS_DIR
        / f"{image_type}_dataset_stats.json"
    )


def history_path(image_type: str) -> Path:
    """Keras training history JSON written by the training scripts."""

    return (
        OUTPUTS_DIR
        / f"{image_type}_history.json"
    )