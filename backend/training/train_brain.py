"""Train the 4-class brain MRI tumor model.

Classes:
- glioma
- meningioma
- notumor
- pituitary

Run:
    python training/train_brain.py
"""

from common import train


if __name__ == "__main__":
    train(
        image_type="brain",
        classes=[
            "glioma",
            "meningioma",
            "notumor",
            "pituitary",
        ],
        model_file="brain_model.keras",
    )
