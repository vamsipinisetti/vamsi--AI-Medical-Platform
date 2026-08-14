"""Train the skin lesion model using all 7 HAM10000 classes."""

from common import train


if __name__ == "__main__":
    train(
        image_type="skin",
        classes=["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
        model_file="skin_model.keras",
    )