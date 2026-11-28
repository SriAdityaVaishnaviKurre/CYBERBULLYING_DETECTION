
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import LayerIntegratedGradients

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

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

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


def explain_text(text, tokenizer, model, label_mapping):
    """
    Explain a prediction using Layer Integrated Gradients.

    Positive attribution:
        Supports the selected prediction relative to the baseline.

    Negative attribution:
        Opposes the selected prediction relative to the baseline.

    These values are attribution estimates, not causal explanations.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter some text to explain.")

    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer does not have a padding token.")

    model.eval()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    input_ids = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs["attention_mask"].to(DEVICE)

    # Select the model's predicted category.
    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).logits

        predicted_index = int(torch.argmax(logits, dim=1).item())

    # Baseline replaces input tokens with padding tokens.
    baseline_ids = torch.full_like(
        input_ids,
        tokenizer.pad_token_id
    )

    # Forward function required by Captum.
    def forward_func(ids, mask):
        outputs = model(
            input_ids=ids,
            attention_mask=mask
        )
        return outputs.logits

    # DistilBERT embedding layer.
    embedding_layer = model.distilbert.embeddings

    integrated_gradients = LayerIntegratedGradients(
        forward_func,
        embedding_layer
    )

    # Calculate token attribution scores.
    attributions = integrated_gradients.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        additional_forward_args=(attention_mask,),
        target=predicted_index,
        n_steps=16,
        internal_batch_size=8
    )

    # Sum embedding dimensions to obtain one score per token.
    token_scores = (
        attributions.sum(dim=-1)
        .squeeze(0)
        .detach()
        .cpu()
        .tolist()
    )

    token_ids = input_ids[0].detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    # Merge WordPiece fragments into readable words.
    merged_tokens = []

    for token, score in zip(tokens, token_scores):

        if token in tokenizer.all_special_tokens:
            continue

        if token.startswith("##") and merged_tokens:
            merged_tokens[-1]["token"] += token[2:]
            merged_tokens[-1]["attribution"] += float(score)

        elif token and all(
            not character.isalnum() and not character.isspace()
            for character in token
        ) and merged_tokens:
            merged_tokens[-1]["token"] += token
            merged_tokens[-1]["attribution"] += float(score)

        else:
            merged_tokens.append({
                "token": token,
                "attribution": float(score)
            })

    return {
        "prediction": label_mapping[str(predicted_index)],
        "tokens": merged_tokens,
        "method": "Layer Integrated Gradients",
        "note": (
            "Token attributions estimate how input tokens contribute "
            "to the selected model output relative to a padding baseline. "
            "They are not proof of causation or model correctness."
        )
    }
