"""MedVision AI - FastAPI backend (simple, single file API layer)."""

import json
import shutil
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import database, prediction as predict_module
from .config import (
    ALLOWED_EXTENSIONS,
    AUGMENTATION,
    BATCH_SIZE,
    CORS_ORIGINS,
    EPOCHS,
    IMAGE_SIZE,
    LEARNING_RATE,
    LOSS,
    LOW_CONFIDENCE_THRESHOLD,
    MAX_FILE_SIZE,
    OPENAI_API_KEY,
    OPTIMIZER,
    PREPROCESSING,
    TASKS,
    UPLOADS_DIR,
    VALIDATION_SPLIT,
    dataset_stats_path,
    history_path,
    metrics_path,
    model_path,
)

app = FastAPI(title="MedVision AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=r"https?://.*",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

database.init_db()

TRAINING_CONFIG = {
    "image_size": f"{IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}",
    "color_mode": "RGB",
    "preprocessing": PREPROCESSING,
    "augmentation": AUGMENTATION,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "optimizer": OPTIMIZER,
    "learning_rate": LEARNING_RATE,
    "loss": LOSS,
    "architecture": "MobileNetV2 + GlobalAveragePooling + Dropout + Dense(softmax)",
    "transfer_learning": "ImageNet weights, base frozen",
    "validation_split": VALIDATION_SPLIT,
}


def _read_json(path: Path):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/api/v1/datasets")
def get_datasets():
    result = []
    for key, task in TASKS.items():
        result.append(
            {
                "key": key,
                "label": task["label"],
                "dataset_name": task["dataset_name"],
                "source": task["dataset_source"],
                "url": task["dataset_url"],
                "task": task["task"],
                "original_classes": task["original_classes"],
                "training_classes": task["classes"],
                "class_mapping": task["class_mapping"],
                "model_file": task["model_file"],
                # Real numbers, written by the training scripts. Null => Not Available.
                "statistics": _read_json(dataset_stats_path(key)),
                "training_config": TRAINING_CONFIG,
            }
        )
    return result


@app.get("/api/v1/models")
def get_models():
    result = {}
    for key, task in TASKS.items():
        available = model_path(key).exists()
        metrics = _read_json(metrics_path(key))
        result[key] = {
            "model": task["model_file"],
            "available": available,
            "status": "READY" if available else "NOT AVAILABLE",
            "label": task["label"],
            "architecture": "MobileNetV2 (transfer learning)",
            "input_shape": [IMAGE_SIZE[0], IMAGE_SIZE[1], 3],
            "output_shape": [len(task["classes"])],
            "classes": task["classes"],
            "parameters": None,
            "training_status": "TRAINED" if available else "NOT TRAINED",
            "evaluation_status": "AVAILABLE" if metrics else "NOT AVAILABLE",
            "metrics": metrics,
            "history": _read_json(history_path(key)),
        }
        if available:
            try:
                model = predict_module.load_model(key)
                result[key]["parameters"] = int(model.count_params())
            except Exception:
                result[key]["parameters"] = None
    return result


def _validate_upload(file: UploadFile, contents: bytes):
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Only JPG, JPEG and PNG files are allowed.")
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(400, "File is larger than the 10 MB limit.")


@app.post("/api/v1/predict")
async def post_predict(image: UploadFile = File(...), image_type: str = Form(...)):
    if image_type not in TASKS:
        raise HTTPException(400, f"Unknown image_type '{image_type}'.")

    contents = await image.read()
    _validate_upload(image, contents)

    if not model_path(image_type).exists():
        raise HTTPException(
            503,
            f"{TASKS[image_type]['model_file']} is not available. Train the model first.",
        )

    stamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    saved_path = UPLOADS_DIR / f"{image_type}_{stamp}{Path(image.filename).suffix.lower()}"
    saved_path.write_bytes(contents)

    try:
        label, confidence, probabilities = predict_module.predict(image_type, saved_path)
    except Exception as error:
        raise HTTPException(500, f"Prediction failed: {error}")

    prediction_id = database.save_prediction(
        image_type, label, confidence, probabilities,
        TASKS[image_type]["model_file"], str(saved_path),
    )

    return {
        "prediction_id": prediction_id,
        "image_type": image_type,
        "prediction": label,
        "confidence": confidence,
        "probabilities": probabilities,
        "model": TASKS[image_type]["model_file"],
        "low_confidence": confidence < LOW_CONFIDENCE_THRESHOLD,
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "category_validation": "Image category validation is not available.",
    }


class IdRequest(BaseModel):
    prediction_id: int


@app.post("/api/v1/explain")
def post_explain(body: IdRequest):
    record = database.get_prediction(body.prediction_id)
    if not record:
        raise HTTPException(404, "Prediction not found.")

    from .gradcam import generate_gradcam

    try:
        path = generate_gradcam(record["image_type"], record["image_path"], record["id"])
    except Exception as error:
        return {"gradcam_available": False, "message": "Grad-CAM explanation unavailable.",
                "error": str(error)}

    database.update_gradcam(record["id"], path)
    return {
        "gradcam_available": True,
        "gradcam_url": f"/api/v1/predictions/{record['id']}/gradcam",
        "explanation": "Grad-CAM highlights regions of the image that contributed to the model prediction.",
    }


@app.post("/api/v1/report")
def post_report(body: IdRequest):
    record = database.get_prediction(body.prediction_id)
    if not record:
        raise HTTPException(404, "Prediction not found.")

    from .report import generate_report

    try:
        text = generate_report(
            record["image_type"], record["prediction"], record["confidence"],
            record["probabilities"], bool(record["gradcam_path"]),
        )
    except Exception as error:
        raise HTTPException(500, f"Report generation failed: {error}")

    database.update_report(record["id"], text)
    return {"prediction_id": record["id"], "report": text}


@app.get("/api/v1/predictions")
def get_predictions():
    return database.list_predictions()


@app.get("/api/v1/predictions/{prediction_id}")
def get_prediction(prediction_id: int):
    record = database.get_prediction(prediction_id)
    if not record:
        raise HTTPException(404, "Prediction not found.")
    record["image_url"] = f"/api/v1/predictions/{prediction_id}/image"
    record["gradcam_url"] = (
        f"/api/v1/predictions/{prediction_id}/gradcam" if record["gradcam_path"] else None
    )
    return record


@app.get("/api/v1/predictions/{prediction_id}/image")
def get_image(prediction_id: int):
    record = database.get_prediction(prediction_id)
    if not record or not record["image_path"] or not Path(record["image_path"]).exists():
        raise HTTPException(404, "Image not found.")
    return FileResponse(record["image_path"])


@app.get("/api/v1/predictions/{prediction_id}/gradcam")
def get_gradcam(prediction_id: int):
    record = database.get_prediction(prediction_id)
    if not record or not record["gradcam_path"] or not Path(record["gradcam_path"]).exists():
        raise HTTPException(404, "Grad-CAM not found.")
    return FileResponse(record["gradcam_path"])

