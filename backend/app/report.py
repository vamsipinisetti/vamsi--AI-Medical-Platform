def generate_report(
    image_type: str,
    prediction: str,
    confidence: float,
    probabilities: dict,
    gradcam_available: bool
) -> str:

    labels = {
        "chest": "Chest X-Ray",
        "skin": "Skin Lesion",
        "brain": "Brain MRI"
    }

    image_label = labels.get(image_type, image_type)

    probability_text = "\n".join(
        f"- {key}: {value * 100:.2f}%"
        for key, value in probabilities.items()
    )

    gradcam_text = (
        "Grad-CAM explanation is available and can be viewed with the prediction."
        if gradcam_available
        else "Grad-CAM explanation is not currently available."
    )

    report = f"""
AI-ASSISTED MEDICAL IMAGE REPORT

1. Image Type
{image_label}

2. AI Model Prediction
{prediction}

3. Model Confidence
{confidence * 100:.2f}%

4. Class Probabilities
{probability_text}

5. General Explanation
The deep learning model analyzed the uploaded {image_label.lower()}
and classified it as {prediction} with a confidence of
{confidence * 100:.2f}%.

This result is an AI model prediction and should not be considered
a confirmed medical diagnosis.

6. Grad-CAM Explanation
{gradcam_text}

7. Recommendation
The result should be reviewed by a qualified medical professional.
Do not use this AI prediction as a substitute for professional
medical diagnosis or treatment.

This report was generated locally from the deep learning model
prediction and does not use an external AI API.
"""

    return report.strip()