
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


class ExplainMockTokenizer:
    pad_token_id = 0
    all_special_tokens = ["[CLS]", "[SEP]"]

    def __call__(self, text, **kwargs):
        return {
            "input_ids": torch.tensor([[101, 10, 11, 102]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1]])
        }

    def convert_ids_to_tokens(self, token_ids):
        return ["[CLS]", "stupid", "##ness", "[SEP]"]


class ExplainMockModel:
    def __init__(self):
        self.distilbert = SimpleNamespace(embeddings=object())
        self.eval_called = False

    def eval(self):
        self.eval_called = True

    def __call__(self, **kwargs):
        return SimpleNamespace(
            logits=torch.tensor([[0.1, 0.2, 0.3, 0.4, 3.0, 0.5]])
        )


def test_explain_text_rejects_empty_input():
    from src.predict import explain_text

    with pytest.raises(ValueError):
        explain_text(
            "",
            ExplainMockTokenizer(),
            ExplainMockModel(),
            LABEL_MAPPING
        )


def test_explain_text_returns_valid_explanation(monkeypatch):
    import src.predict as predict_module

    class FakeLayerIntegratedGradients:
        def __init__(self, forward_func, layer):
            self.forward_func = forward_func
            self.layer = layer

        def attribute(self, **kwargs):
            return torch.tensor([[
                [0.0, 0.0],
                [0.5, -0.1],
                [0.2, 0.3],
                [0.0, 0.0]
            ]])

    monkeypatch.setattr(
        predict_module,
        "LayerIntegratedGradients",
        FakeLayerIntegratedGradients
    )

    tokenizer = ExplainMockTokenizer()
    model = ExplainMockModel()

    result = predict_module.explain_text(
        "stupidness",
        tokenizer,
        model,
        LABEL_MAPPING
    )

    assert result["prediction"] == "other_cyberbullying"
    assert result["method"] == "Layer Integrated Gradients"
    assert "tokens" in result
    assert "note" in result
    assert model.eval_called is True


def test_explain_text_merges_subwords_and_removes_special_tokens(monkeypatch):
    import src.predict as predict_module

    class FakeLayerIntegratedGradients:
        def __init__(self, forward_func, layer):
            pass

        def attribute(self, **kwargs):
            return torch.tensor([[
                [0.0, 0.0],
                [0.5, -0.1],
                [0.2, 0.3],
                [0.0, 0.0]
            ]])

    monkeypatch.setattr(
        predict_module,
        "LayerIntegratedGradients",
        FakeLayerIntegratedGradients
    )

    result = predict_module.explain_text(
        "stupidness",
        ExplainMockTokenizer(),
        ExplainMockModel(),
        LABEL_MAPPING
    )

    assert len(result["tokens"]) == 1
    assert result["tokens"][0]["token"] == "stupidness"
    assert abs(result["tokens"][0]["attribution"] - 0.9) < 1e-6
    assert all(
        token["token"] not in ["[CLS]", "[SEP]"]
        for token in result["tokens"]
    )
