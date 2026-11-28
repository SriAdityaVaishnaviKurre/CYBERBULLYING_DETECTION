
import pytest
import torch
from types import SimpleNamespace

from src.predict import predict_text


LABEL_MAPPING = {
    "0": "age",
    "1": "ethnicity",
    "2": "gender",
    "3": "not_cyberbullying",
    "4": "other_cyberbullying",
    "5": "religion",
}


class MockTokenizer:
    def __call__(self, text, **kwargs):
        return {
            "input_ids": torch.tensor([[1, 2, 3]])
        }


class MockModel:
    def __call__(self, **kwargs):
        return SimpleNamespace(
            logits=torch.tensor([[0.1, 0.2, 0.3, 3.0, 0.4, 0.5]])
        )


def test_predict_text_rejects_empty_input():
    with pytest.raises(ValueError):
        predict_text(
            "",
            MockTokenizer(),
            MockModel(),
            LABEL_MAPPING
        )


def test_predict_text_rejects_whitespace():
    with pytest.raises(ValueError):
        predict_text(
            "   ",
            MockTokenizer(),
            MockModel(),
            LABEL_MAPPING
        )


def test_predict_text_returns_expected_structure():
    result = predict_text(
        "A sample message",
        MockTokenizer(),
        MockModel(),
        LABEL_MAPPING
    )

    assert result["prediction"] == "not_cyberbullying"
    assert "confidence" in result
    assert "scores" in result


def test_predict_text_returns_all_six_category_scores():
    result = predict_text(
        "A sample message",
        MockTokenizer(),
        MockModel(),
        LABEL_MAPPING
    )

    assert set(result["scores"].keys()) == set(LABEL_MAPPING.values())
    assert all(0 <= score <= 100 for score in result["scores"].values())


def test_top_model_score_matches_predicted_category():
    result = predict_text(
        "A sample message",
        MockTokenizer(),
        MockModel(),
        LABEL_MAPPING
    )

    assert result["confidence"] == result["scores"][result["prediction"]]
