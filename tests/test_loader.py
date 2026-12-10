"""Tests for hfloader.warm / predict / describe with a fake pipeline."""

import types

import pytest
from PIL import Image

import hfloader
from hfloader import config


def test_predict_text(make_info, hub_returns, fake_pipeline):
    info = make_info()
    hub_returns(info)
    calls = fake_pipeline(lambda d, **k: [{"label": "POS", "score": 0.9}])

    result = hfloader.predict(text="great", top_k=1, accept="ignored")

    assert result == {
        "model": "acme/tiny-model",
        "revision": info.sha,
        "task": "text-classification",
        "predictions": [{"label": "POS", "score": 0.9}],
    }
    assert calls == [("great", {"top_k": 1, "truncation": True})]


def test_predict_empty_text(make_info, hub_returns, fake_pipeline):
    hub_returns(make_info())
    fake_pipeline(lambda d, **k: [])
    with pytest.raises(ValueError, match="empty"):
        hfloader.predict(text="   ")


def test_predict_image_from_upload(
    make_info, hub_returns, fake_pipeline, tmp_path
):
    hub_returns(make_info(pipeline_tag="image-classification"))
    calls = fake_pipeline(lambda d, **k: [{"label": "cat", "score": 1.0}])
    path = tmp_path / "upload.tmp"  # DEEPaaS stores uploads without suffix
    Image.new("L", (8, 6)).save(path, format="PNG")
    upload = types.SimpleNamespace(
        filename=str(path), original_filename="cat.png"
    )

    result = hfloader.predict(input_file=upload)

    assert result["predictions"] == [{"label": "cat", "score": 1.0}]
    image = calls[0][0]
    assert image.mode == "RGB" and image.size == (8, 6)


def test_predict_audio_passes_bytes(
    make_info, hub_returns, fake_pipeline, tmp_path
):
    hub_returns(make_info(pipeline_tag="audio-classification"))
    calls = fake_pipeline(lambda d, **k: [{"label": "dog", "score": 1.0}])
    path = tmp_path / "sound.wav"
    path.write_bytes(b"RIFFdata")

    hfloader.predict(input_file=str(path))

    assert calls[0][0] == b"RIFFdata"


def test_predict_video_passes_the_path(
    make_info, hub_returns, fake_pipeline, tmp_path
):
    hub_returns(make_info(pipeline_tag="video-classification"))
    calls = fake_pipeline(lambda d, **k: [{"label": "dance", "score": 1.0}])
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"video")

    hfloader.predict(input_file=str(path))

    assert calls[0][0] == str(path)


def test_missing_file(make_info, hub_returns, fake_pipeline):
    hub_returns(make_info(pipeline_tag="object-detection"))
    fake_pipeline(lambda d, **k: [])
    with pytest.raises(ValueError, match="input_file"):
        hfloader.predict()


def test_pipeline_is_loaded_once(make_info, hub_returns, monkeypatch):
    hub_returns(make_info())
    built = []

    def build(spec):
        built.append(spec.model_id)
        return lambda d, **k: []

    monkeypatch.setattr(hfloader, "_build_pipeline", build)
    hfloader.warm()
    hfloader.predict(text="a")
    hfloader.predict(text="b")
    assert built == ["acme/tiny-model"]


def test_ineligible_model_is_not_loaded(make_info, hub_returns, monkeypatch):
    hub_returns(make_info(tags=["custom_code", "license:mit"]))
    monkeypatch.setattr(
        hfloader, "_build_pipeline", lambda spec: pytest.fail("loaded")
    )
    with pytest.raises(RuntimeError, match="trust_remote_code"):
        hfloader.warm()


def test_build_pipeline_arguments(make_info, hub_returns, monkeypatch):
    """The real `pipeline()` is called pinned, and without remote code."""
    info = make_info()
    hub_returns(info)
    monkeypatch.setattr(config, "HF_TOKEN", "hf_xxx")
    seen = {}

    def fake_factory(**kwargs):
        seen.update(kwargs)
        return lambda d, **k: []

    fake_transformers = types.SimpleNamespace(pipeline=fake_factory)
    monkeypatch.setitem(
        __import__("sys").modules, "transformers", fake_transformers
    )
    hfloader.warm()
    assert seen == {
        "task": "text-classification",
        "model": "acme/tiny-model",
        "revision": info.sha,
        "token": "hf_xxx",
        "device": "cpu",
        "trust_remote_code": False,
        "model_kwargs": {"use_safetensors": True},
    }


def test_describe(make_info, hub_returns):
    hub_returns(make_info(pipeline_tag="object-detection"))
    info = hfloader.describe()
    assert info["model_id"] == "acme/tiny-model"
    assert info["source"] == "https://huggingface.co/acme/tiny-model"
    assert info["input"] == "input_file" and info["input_kind"] == "image"
    assert info["options"]["threshold"]["default"] == 0.5
    assert info["not_eligible_because"] == []


def test_describe_has_fair4ml_record(make_info, hub_returns):
    info = make_info(
        tags=[
            "transformers",
            "license:apache-2.0",
            "base_model:google-bert/bert-base-uncased",
            "base_model:finetune:google-bert/bert-base-uncased",
            "dataset:stanfordnlp/sst2",
        ]
    )
    hub_returns(info)
    record = hfloader.describe()["fair4ml"]
    assert record["@type"] == "fair4ml:MLModel"
    assert record["version"] == info.sha
    assert record["identifier"] == f"hf:acme/tiny-model@{info.sha}"
    assert record["license"] == "https://spdx.org/licenses/apache-2.0"
    assert record["fair4ml:mlTask"] == "text-classification"
    assert record["fair4ml:fineTunedFrom"] == [
        "https://huggingface.co/google-bert/bert-base-uncased"
    ]
    assert record["fair4ml:trainedOn"] == [
        "https://huggingface.co/datasets/stanfordnlp/sst2"
    ]
    eligible = record["additionalProperty"][0]
    assert eligible["name"] == "eligible" and eligible["value"] is True
