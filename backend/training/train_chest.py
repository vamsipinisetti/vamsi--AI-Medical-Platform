"""Train the chest X-ray pneumonia model.

Dataset: Kaggle "Chest X-Ray Images (Pneumonia)".
Arrange the images as:
  backend/datasets/chest/NORMAL/*.jpeg
  backend/datasets/chest/PNEUMONIA/*.jpeg

Run:  python training/train_chest.py
"""

from common import train

if __name__ == "__main__":
    train(image_type="chest", classes=["NORMAL", "PNEUMONIA"], model_file="chest_model.keras")
