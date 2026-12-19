from types import SimpleNamespace

import requests

from wenbi import model


def test_academic_signature_targets_a_standalone_lecture_article(monkeypatch):
    captured = {}

    class FakeSignature:
        pass

    class FakePredict:
        def __init__(self, signature):
            captured["instructions"] = signature.__doc__

        def __call__(self, **kwargs):
            captured["input"] = kwargs
            return SimpleNamespace(academic_text="祈祷需要持续的操练。")

    fake_dspy = SimpleNamespace(
        Signature=FakeSignature,
        InputField=lambda **kwargs: kwargs,
        OutputField=lambda **kwargs: kwargs,
        Predict=FakePredict,
    )
    monkeypatch.setattr(model, "configure_lm", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "_import_dspy", lambda: fake_dspy)
    monkeypatch.setattr(model, "segment", lambda *args, **kwargs: "嗯，讲者说祈祷需要操练。")

    result = model.academic(
        "lecture.vtt",
        llm="test/model",
        academic_lang="Chinese",
    )

    assert result == "祈祷需要持续的操练。"
    assert captured["input"] == {
        "input_text": "嗯，讲者说祈祷需要操练。",
        "target_language": "Chinese",
    }

    instructions = captured["instructions"]
    assert "standalone academic lecture-article" in instructions
    assert "Do not summarize" in instructions
    assert "at least 80%" in instructions
    assert "non-whitespace character count" in instructions
    assert "讲者说" in instructions
    assert "Never use 讲者说" in instructions
    assert "personal recollection" in instructions
    assert "contemporary social or political comment" in instructions
    assert "classroom management" in instructions
    assert "not merely replace colloquial words" in instructions.lower()
    assert "avoid referring to the lecturer altogether" in instructions
    assert "Simplified Chinese" in instructions
    assert "Preserve ALL footnote references" in instructions


def test_ollama_configuration_uses_openai_compatible_endpoint(monkeypatch):
    captured = {}

    class FakeLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_dspy = SimpleNamespace(
        LM=FakeLM,
        configure=lambda lm: captured.setdefault("configured_lm", lm),
    )
    monkeypatch.setattr(model, "_import_dspy", lambda: fake_dspy)
    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(status_code=200),
    )

    model.configure_lm("ollama/deepseek-v4-pro:cloud", max_tokens=128)

    assert captured["model"] == "openai/deepseek-v4-pro:cloud"
    assert captured["api_base"] == "http://localhost:11434/v1"
    assert captured["api_key"]
    assert captured["max_tokens"] == 128
    assert "base_url" not in captured