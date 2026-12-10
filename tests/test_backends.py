"""Tests for the library backends (hfloader.backends).

timm, torch and sentence-transformers are replaced by small fakes, so
these tests check how the loader calls them, not the libraries.
"""

import sys
import types

import numpy as np
import pytest

import hfloader
from hfloader import backends, hub


def spec_for(make_info, library, task):
    return hub.spec_from_info(
        make_info(library_name=library, pipeline_tag=task)
    )


def test_every_library_has_a_backend():
    assert backends.SUPPORTED_LIBRARIES == (
        "transformers",
        "timm",
        "sentence-transformers",
    )
    assert "sentence-similarity" not in backends.BACKENDS["transformers"].tasks
    assert "depth-estimation" in backends.BACKENDS["transformers"].tasks


def test_for_spec_refuses_unknown_library(make_info):
    with pytest.raises(RuntimeError, match="keras"):
        backends.for_spec(spec_for(make_info, "keras", "text-classification"))


def test_libraries_for_task():
    assert backends.libraries_for_task("image-classification") == [
        "transformers",
        "timm",
    ]
    assert backends.libraries_for_task("feature-extraction") == [
        "transformers",
        "sentence-transformers",
    ]
    assert backends.libraries_for_task("sentence-similarity") == [
        "sentence-transformers"
    ]


# ------------------------------------------------------------------ timm


def test_timm_load_uses_the_downloaded_folder(make_info, monkeypatch):
    calls = {}

    class FakeModel:
        pretrained_cfg = {"label_names": ["cat", "dog"]}

        def eval(self):
            return self

        def to(self, device):
            calls["device"] = device
            return self

    def create_model(name, pretrained):
        calls["create_model"] = (name, pretrained)
        return FakeModel()

    data = types.SimpleNamespace(
        resolve_model_data_config=lambda model: {"input_size": (3, 8, 8)},
        create_transform=lambda **cfg: ("transform", cfg),
    )
    monkeypatch.setitem(
        sys.modules,
        "timm",
        types.SimpleNamespace(create_model=create_model, data=data),
    )

    def snapshot(spec, patterns):
        calls["patterns"] = patterns
        return "/cache/timm-model"

    monkeypatch.setattr(backends, "_snapshot", snapshot)

    spec = spec_for(make_info, "timm", "image-classification")
    runner = backends.for_spec(spec).load(spec, "cpu")

    assert calls["create_model"] == ("local-dir:/cache/timm-model", True)
    assert calls["patterns"] == ("*.safetensors", "*.json")
    assert calls["device"] == "cpu"
    assert runner.labels == ["cat", "dog"]
    assert runner.transform[1]["is_training"] is False


def test_timm_labels_from_the_repository():
    def model(cfg):
        return types.SimpleNamespace(pretrained_cfg=cfg)

    assert backends.timm_labels(model({"label_names": ["a", "b"]})) == [
        "a",
        "b",
    ]
    described = {
        "label_names": ["n1", "n2"],
        "label_descriptions": {"n1": "tench", "n2": "goldfish"},
    }
    assert backends.timm_labels(model(described)) == ["tench", "goldfish"]


def test_timm_run_passes_top_k():
    class Runner:
        def classify(self, image, top_k=5):
            self.top_k = top_k
            return [{"label": "cat", "score": np.float32(0.75)}]

    runner = Runner()
    result = backends.BACKENDS["timm"].run(
        "image-classification", runner, "img", {"top_k": 2, "accept": "x"}
    )
    assert runner.top_k == 2
    assert result == [{"label": "cat", "score": 0.75}]


def test_timm_label_falls_back_to_index():
    model = backends.TimmModel(None, None, ["cat"], "cpu")
    assert model.label(0) == "cat"
    assert model.label(5) == "5"


# ------------------------------------------------- sentence-transformers


class FakeSentenceModel:
    """Embeds a text as fixed vectors, like SentenceTransformer.encode."""

    vectors = {
        "a cat": [1.0, 0.0],
        "a kitten": [0.8, 0.6],
        "a car": [0.0, 1.0],
    }

    def encode(self, texts, output_value=None, **kwargs):
        if output_value == "token_embeddings":
            return np.ones((3, 2), dtype="float32")
        if isinstance(texts, str):
            return np.array(self.vectors[texts])
        return np.array([self.vectors[text] for text in texts])


def test_sentence_transformers_load(make_info, monkeypatch):
    calls = {}

    def SentenceTransformer(folder, device, trust_remote_code):
        calls.update(folder=folder, device=device, remote=trust_remote_code)
        return FakeSentenceModel()

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(SentenceTransformer=SentenceTransformer),
    )
    monkeypatch.setattr(backends, "_snapshot", lambda spec, patterns: "/st")
    spec = spec_for(make_info, "sentence-transformers", "sentence-similarity")
    backends.for_spec(spec).load(spec, "cuda:0")
    assert calls == {"folder": "/st", "device": "cuda:0", "remote": False}


def test_sentence_similarity():
    result = backends.BACKENDS["sentence-transformers"].run(
        "sentence-similarity",
        FakeSentenceModel(),
        "a cat",
        {"sentences": "a kitten\n\n a car \n"},
    )
    assert result == [
        {"sentence": "a kitten", "score": pytest.approx(0.8)},
        {"sentence": "a car", "score": pytest.approx(0.0)},
    ]


def test_sentence_similarity_needs_sentences():
    with pytest.raises(ValueError, match="at least one sentence"):
        backends.similarity(FakeSentenceModel(), "a cat", "  \n ")


def test_sentence_embedding():
    backend = backends.BACKENDS["sentence-transformers"]
    result = backend.run(
        "feature-extraction", FakeSentenceModel(), "a car", {}
    )
    assert result == {"pooling": "model", "shape": [2], "embedding": [0, 1]}
    tokens = backend.run(
        "feature-extraction",
        FakeSentenceModel(),
        "a car",
        {"pooling": "none"},
    )
    assert tokens["shape"] == [3, 2]


# ------------------------------------------------------------ the loader


def test_predict_goes_through_the_backend(make_info, hub_returns, monkeypatch):
    hub_returns(make_info(library_name="timm", pipeline_tag="image-classification"))

    class Runner:
        def classify(self, image, top_k=5):
            return [{"label": "cat", "score": 0.5}]

    monkeypatch.setattr(hfloader, "_build_pipeline", lambda spec: Runner())
    monkeypatch.setattr(hfloader, "_load_input", lambda spec, args: "img")
    result = hfloader.predict(top_k=1)
    assert result["predictions"] == [{"label": "cat", "score": 0.5}]

