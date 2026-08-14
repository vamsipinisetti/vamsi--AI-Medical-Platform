Visionary Health AI

🩺 Overview

Visionary Health AI is an AI-based medical image classification project.

The main idea is simple:

User gives a medical image → the backend loads the correct AI model → the model analyzes the image → the system returns a predicted class and confidence.

The project uses TensorFlow/Keras and MobileNetV2 transfer learning to build image-classification models.

This project is intended as an AI assistance/research system, not as a replacement for a qualified medical professional.

🎯 What the Project Does

The backend is designed around medical image classification tasks such as:

🧠 Brain MRI classification

🩹 Skin lesion classification

Other medical-image models can follow the same training structure

Each model is trained for its own image type and its own set of classes.

For example, the brain model currently uses these four classes:

glioma

meningioma

notumor

pituitary

The recorded brain dataset contains 5,600 images, with an 80/20 training-validation split:

Training: 4,480 images

Validation: 1,120 images

The skin training configuration is designed around approximately 10,015 images and 7 classes.

🏗️ Project Architecture

The project can be understood as four main parts:

                    ┌─────────────────────┐
                    │       User          │
                    │   Uploads Image     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │      Frontend       │
                    │  User Interface     │
                    └──────────┬──────────┘
                               │
                         API Request
                               │
                               ▼
                    ┌─────────────────────┐
                    │       Backend       │
                    │   Python / API      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Trained Keras     │
                    │   MobileNetV2       │
                    │      Model          │
                    └──────────┬──────────┘
                               │
                         Prediction
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Prediction Result   │
                    │ Class + Confidence  │
                    └─────────────────────┘

🧠 AI Model

The core model is based on MobileNetV2.

Instead of training a large neural network completely from zero, the project uses a model that has already learned useful visual features from ImageNet.

The project then adapts those features to medical image classification.

The model is named:

MedVision_MobileNetV2

The model accepts images of:

224 × 224 × 3

The basic model flow is:

Input Image
     ↓
Data Augmentation
     ↓
MobileNetV2 Preprocessing
     ↓
MobileNetV2 Backbone
     ↓
Global Average Pooling
     ↓
Dense Layer (256)
     ↓
Dropout
     ↓
Softmax Classification
     ↓
Prediction

🔄 Data Augmentation

The model uses moderate augmentation before classification.

The current model includes:

Random horizontal flip

Random rotation

Random zoom

Random translation

Random contrast

The augmentation is intentionally moderate because excessive image transformation was found to hurt validation performance in earlier experiments.

🎓 Training Strategy

Training happens in two stages.

Stage 1 — Train the Classification Head

Initially, the MobileNetV2 ImageNet backbone is frozen.

Only the new classification layers are trained.

MobileNetV2
     │
     ├── Frozen
     │
     ▼
Classification Head
     │
     └── Train

The project monitors:

val_accuracy

The best model is saved using ModelCheckpoint.

It also uses:

ReduceLROnPlateau

EarlyStopping

class weights

Stage 2 — Fine-Tune MobileNetV2

After the classification head has learned, the project starts fine-tuning the upper part of MobileNetV2.

Approximately the last 50 layers are considered for fine-tuning.

Earlier layers remain frozen because they contain general visual features that are still useful.

Batch-normalization layers are kept frozen.

A smaller learning rate is used:

3e-5

This helps adapt the pretrained model without changing it too aggressively.

⚖️ Class Imbalance Handling

Medical datasets are often not perfectly balanced.

The project therefore calculates class weights.

Instead of applying extremely strong weights directly, it uses a moderated approach:

raw weight
     ↓
square root
     ↓
limit between 0.70 and 3.0
     ↓
final class weight

This gives minority classes additional importance while reducing the risk of making the model over-predict minority classes.

📂 Dataset Structure

The training code expects datasets to be organized by image type and class.

Example:

backend/
│
├── datasets/
│   ├── brain/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   │
│   └── skin/
│       ├── class_1/
│       ├── class_2/
│       ├── ...
│       └── class_7/

The class names are inferred from the directory structure.

🧪 Dataset Loading

The training system uses:

tf.keras.utils.image_dataset_from_directory()

Important settings include:

image size     = 224 × 224
color          = RGB
label mode     = categorical
validation     = 20%
seed           = 42

Using the same seed makes the training/validation split deterministic.

📁 Backend Structure

The backend follows this general structure:

backend/
│
├── app/
│   └── config.py
│
├── datasets/
│   ├── brain/
│   └── skin/
│
├── models/
│   ├── brain_stage1_best.keras
│   ├── brain_stage2_best.keras
│   ├── skin_stage1_best.keras
│   └── skin_stage2_best.keras
│
├── outputs/
│   └── training results / generated outputs
│
└── training/
    ├── common.py
    ├── train_brain.py
    └── train_skin.py

The exact files can grow as additional models and API functionality are added.

🏋️ Training a Model

Training scripts are stored inside:

backend/training/

For example, the brain model can be started with:

cd backend
python training/train_brain.py

The training process:

1. Find dataset
2. Load training/validation images
3. Calculate class distribution
4. Calculate moderated class weights
5. Build MobileNetV2 model
6. Train classification head
7. Save best Stage 1 model
8. Fine-tune MobileNetV2
9. Save best Stage 2 model
10. Report best validation accuracy

💾 Model Files

The training system saves Keras models under:

backend/models/

Examples:

brain_stage1_best.keras
brain_stage2_best.keras
skin_stage1_best.keras
skin_stage2_best.keras

The stage2 model is the fine-tuned model.

📊 Training Example

A recorded brain training run found:

Dataset:
5,600 images

Classes:
4

Training:
4,480 images

Validation:
1,120 images

Model:
MobileNetV2

Parameters:
2,586,948

The first recorded epoch reached approximately:

Training accuracy:    68.15%
Validation accuracy:  82.41%

These numbers are from a specific training run and should not be treated as a guaranteed production accuracy.

🧩 Important Python Compatibility

The project currently uses a TensorFlow/Keras stack based on:

TensorFlow 2.13.0
Keras 2.13.1
Python 3.8

A recorded environment installation also included:

numpy 1.24.3

It is strongly recommended to keep the training and inference environments on the same TensorFlow/Keras versions.

⚠️ Important Model Loading Issue

One issue encountered during development is a Keras serialization/version mismatch.

The error looks similar to:

Could not deserialize class 'Functional'
because its parent module
keras.src.engine.functional cannot be imported

This normally means that a model was saved using one Keras/TensorFlow environment and is being loaded using a different incompatible environment.

Recommended solution

Use the same TensorFlow/Keras versions for:

Training
   ↓
Model saving
   ↓
Backend inference

For the current project, the recorded environment is:

TensorFlow 2.13.0
Keras 2.13.1

Do not randomly upgrade Keras or TensorFlow after creating the model without checking model compatibility.

🛠️ Known Training Issue

During development, the project also encountered:

ValueError:
The following argument(s) are not supported
with the native Keras format: ['options']

This occurred while saving a .keras model during a TensorFlow/Keras 2.13 environment.

If this happens again, check the exact TensorFlow/Keras versions and the checkpoint/save configuration before changing the model architecture.

🚀 Basic Setup

1. Clone or open the project

git clone <your-repository-url>
cd visionary-health-ai-main

If the repository is already downloaded:

cd visionary-health-ai-main

2. Open the backend

cd backend

3. Create a virtual environment

Windows:

python -m venv venv
venv\Scripts\activate

Linux/macOS:

python -m venv venv
source venv/bin/activate

4. Install dependencies

Use the project's dependency file if available:

pip install -r requirements.txt

For the recorded ML environment, the important versions are:

Python 3.8
TensorFlow 2.13.0
Keras 2.13.1
NumPy 1.24.3

▶️ Running the Project

The project has two main workflows.

Workflow 1 — Training

Dataset
   ↓
Training Script
   ↓
MobileNetV2
   ↓
Stage 1
   ↓
Stage 2 Fine-Tuning
   ↓
.keras Model

Example:

python training/train_brain.py

Workflow 2 — Prediction

User Image
   ↓
Backend API
   ↓
Load trained model
   ↓
Resize image to 224×224
   ↓
Run model
   ↓
Softmax probabilities
   ↓
Return prediction


📌 Development Philosophy

The project focuses on:

Transfer learning instead of training a huge network from scratch

Moderate data augmentation

Controlled fine-tuning

Validation accuracy monitoring

Class imbalance handling

Reproducible dataset splitting

Saving the best model

Keeping training and inference environments compatible

🧠 Simple Explanation

If you are new to the project, remember these five things:

1. Dataset

Images are placed into folders based on their class.

image → class folder

2. Training

MobileNetV2 learns how to recognize the project's medical-image classes.

Images → MobileNetV2 → trained model

3. Model

The trained model is saved as a .keras file.

brain_stage2_best.keras

4. Backend

The backend loads the model and accepts images for prediction.

API → Model → Prediction

5. Frontend

The user interacts with the system through the application interface and sends images to the backend.

User → Frontend → Backend → AI Model → Result

⚕️ Medical Disclaimer

This project is an AI/ML research and assistance system.

Predictions generated by the model should not be considered a medical diagnosis.

Medical decisions should always be made by qualified healthcare professionals using appropriate clinical information, examination, and validated diagnostic procedures.

📌 Current Project Status

The machine-learning training pipeline is implemented around MobileNetV2 transfer learning, including:

Dataset loading

80/20 validation split

Class-weight calculation

Data augmentation

MobileNetV2 preprocessing

Two-stage training

Fine-tuning

Model checkpointing

Early stopping

Learning-rate reduction

.keras model output

The main remaining deployment concern identified during development is maintaining a compatible TensorFlow/Keras environment between model training and backend prediction.

👨‍💻 Project

Visionary Health AI

An AI-powered medical image classification project built with Python, TensorFlow/Keras, and MobileNetV2.