"""Shared fixtures. No test needs the network, torch or transformers:
the Hub metadata and the pipelines are replaced by small fakes.
"""

# pylint: disable=redefined-outer-name
import types

import pytest

import hfloader
from hfloader import compat, config, hub, model_card

MODEL_ID = "acme/tiny-model"


def make_info(**overrides):
    """Return an object shaped like `huggingface_hub.ModelInfo`.

    Without overrides it describes a model that passes every rule.
    """
    data = {
        "id": MODEL_ID,
        "sha": "0123456789abcdef0123456789abcdef01234567",
        "pipeline_tag": "text-classification",
        "library_name": "transformers",
        "tags": ["transformers", "safetensors", "license:apache-2.0"],
        "gated": False,
        "private": False,
        "disabled": False,
        "downloads": 1000,
        "likes": 10,
        "config": {"model_type": "bert"},
        "card_data": None,
        "last_modified": None,
        "siblings": [
            types.SimpleNamespace(rfilename="config.json", size=600),
            types.SimpleNamespace(
                rfilename="model.safetensors", size=250 * 1024**2
            ),
            # another copy of the weights that is never downloaded
            types.SimpleNamespace(
                rfilename="onnx/model.onnx", size=900 * 1024**3
            ),
        ],
    }
    data.update(overrides)
    return types.SimpleNamespace(**data)


@pytest.fixture(name="make_info")
def make_info_fixture():
    """Factory for fake Hub metadata."""
    return make_info


@pytest.fixture(autouse=True)
def clean_state(monkeypatch, tmp_path):
    """Give every test the default configuration and empty caches."""
    monkeypatch.setattr(config, "MODEL_NAME", MODEL_ID)
    monkeypatch.setattr(config, "MODEL_REVISION", None)
    monkeypatch.setattr(config, "TASK_OVERRIDE", None)
    monkeypatch.setattr(config, "HF_TOKEN", None)
    monkeypatch.setattr(config, "ENFORCE_ELIGIBILITY", True)
    monkeypatch.setattr(config, "MAX_MODEL_SIZE_GB", 5.0)
    monkeypatch.setattr(
        config,
        "ALLOWED_LIBRARIES",
        frozenset({"transformers", "timm", "sentence-transformers"}),
    )
    monkeypatch.setattr(config, "DEVICE", "cpu")
    monkeypatch.setattr(
        config, "FILTERED_MODELS_FILE", tmp_path / "filtered_models.json"
    )
    monkeypatch.setattr(hfloader, "_PIPELINE", None)
    # the model card and config.json are never downloaded in the tests
    monkeypatch.setattr(model_card, "_download", lambda *args: None)
    # the architecture check sees no installed library, wherever the tests
    # run (tests/test_compat.py gives it its own lists)
    monkeypatch.setattr(
        compat, "transformers_model_types", lambda: (None, None)
    )
    monkeypatch.setattr(compat, "timm_architectures", lambda: (None, None))
    hub.get_model_spec.cache_clear()
    model_card.fetch_repo_files.cache_clear()
    yield
    hub.get_model_spec.cache_clear()
    model_card.fetch_repo_files.cache_clear()


@pytest.fixture
def hub_returns(monkeypatch):
    """Make the Hub return the given fake metadata (or raise an error)."""

    def install(info):
        def fake_fetch(model_id, revision=None, token=None):
            if isinstance(info, Exception):
                raise info
            return info

        monkeypatch.setattr(hub, "fetch_model_info", fake_fetch)

    return install


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Replace the transformers pipeline by a function of our own.

    Returns the list of calls made to it, as (data, kwargs) tuples.
    """

    def install(function, **attributes):
        calls = []

        def pipe(data, **kwargs):
            calls.append((data, kwargs))
            return function(data, **kwargs)

        for name, value in attributes.items():
            setattr(pipe, name, value)
        monkeypatch.setattr(hfloader, "_build_pipeline", lambda spec: pipe)
        return calls

    return install
