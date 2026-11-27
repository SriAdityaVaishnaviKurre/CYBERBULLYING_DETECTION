
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Hugging Face model repository
MODEL_ID = "KSAVaishnavi123/cyberbullying-distilbert"

# Use CPU for prediction
DEVICE = torch.device("cpu")


def load_model():
    """Download and load the DistilBERT model from Hugging Face."""

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

    model.to(DEVICE)
    model.eval()

    # Load label mapping from the repository
    from huggingface_hub import hf_hub_download
    import json

    label_file = hf_hub_download(
        repo_id=MODEL_ID,
        filename="label_mapping.json"
    )

    with open(label_file, "r", encoding="utf-8") as file:
        label_mapping = json.load(file)

    return tokenizer, model, label_mapping


def predict_text(text, tokenizer, model, label_mapping):
    """Predict the cyberbullying category for a text."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter some text to analyze.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_index = int(torch.argmax(probabilities).item())
    predicted_label = label_mapping[str(predicted_index)]

    scores = {
        label_mapping[str(index)]: round(float(score.item()) * 100, 2)
        for index, score in enumerate(probabilities)
    }

    return {
        "prediction": predicted_label,
        "confidence": scores[predicted_label],
        "scores": scores
    }
