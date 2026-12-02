"""Tests for the DEEPaaS interface (`api` package).

They need the package installed (`pip install -e .`), because `api.config`
reads the package metadata, and webargs/marshmallow for the schemas. They
are skipped otherwise.
"""

# pylint: disable=redefined-outer-name
from importlib import metadata

import pytest

pytest.importorskip("webargs")
try:
    metadata.metadata("hfloader")
except metadata.PackageNotFoundError:
    pytest.skip("hfloader is not installed", allow_module_level=True)

import api  # noqa: E402
from api import schemas  # noqa: E402


@pytest.fixture(autouse=True)
def clear_schema_cache():
    schemas.pred_args_schema.cache_clear()
    yield
    schemas.pred_args_schema.cache_clear()


def test_text_model_form(make_info, hub_returns):
    hub_returns(make_info())
    fields = api.get_predict_args()
    assert list(fields) == ["model_name", "text", "top_k", "accept"]
    assert fields["text"].required
    assert fields["top_k"].load_default == 5
    assert fields["accept"].metadata["location"] == "headers"


def test_image_model_form(make_info, hub_returns):
    hub_returns(make_info(pipeline_tag="object-detection"))
    fields = api.get_predict_args()
    assert list(fields) == ["model_name", "input_file", "threshold", "accept"]
    assert fields["input_file"].metadata["type"] == "file"
    assert fields["input_file"].metadata["location"] == "form"


def test_form_validates_options(make_info, hub_returns):
    import marshmallow

    hub_returns(make_info(pipeline_tag="zero-shot-classification"))
    schema = schemas.pred_args_schema()()
    loaded = schema.load({"text": "hi", "candidate_labels": "a,b"})
    assert loaded["multi_label"] is False
    assert loaded["model_name"] == "acme/tiny-model"
    assert loaded["accept"] == "application/json"
    with pytest.raises(marshmallow.ValidationError):
        schema.load({"text": "hi"})  # candidate_labels is required
    with pytest.raises(marshmallow.ValidationError):
        schema.load(
            {"text": "hi", "candidate_labels": "a", "model_name": "other"}
        )


def test_range_validation(make_info, hub_returns):
    import marshmallow

    hub_returns(make_info(pipeline_tag="object-detection"))
    schema = schemas.pred_args_schema()()
    with pytest.raises(marshmallow.ValidationError):
        schema.load({"input_file": "x", "threshold": 1.5})


def test_predict_and_metadata(make_info, hub_returns, fake_pipeline):
    hub_returns(make_info())
    fake_pipeline(lambda d, **k: [{"label": "POS", "score": 0.9}])
    args = schemas.pred_args_schema()().load({"text": "great"})
    result = api.predict(**args)
    assert result["predictions"] == [{"label": "POS", "score": 0.9}]

    meta = api.get_metadata()
    assert meta["model_info"]["task"] == "text-classification"
    assert meta["version"]


def test_warm_wraps_errors(make_info, hub_returns):
    hub_returns(make_info(gated="auto"))
    with pytest.raises(RuntimeError, match="gated"):
        api.warm()
