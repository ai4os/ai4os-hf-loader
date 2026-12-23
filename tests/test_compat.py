"""Tests for the architecture check (hfloader.compat)."""

import json

import pytest

from hfloader import compat, filter_models, hub

MODEL_TYPES = ("5.24.1", frozenset({"bert", "vit", "distilbert", "tapas"}))
TIMM = ("1.0.31", frozenset({"resnet50", "vit_base_patch16_224"}))


@pytest.fixture
def libraries(monkeypatch):
    """The installed libraries know MODEL_TYPES and TIMM."""
    monkeypatch.setattr(compat, "transformers_model_types", lambda: MODEL_TYPES)
    monkeypatch.setattr(compat, "timm_architectures", lambda: TIMM)


def spec_of(make_info, **overrides):
    return hub.spec_from_info(make_info(**overrides))


def test_known_model_type_passes(make_info, libraries):
    spec = spec_of(make_info, config={"model_type": "bert"})
    assert compat.unsupported_reason(spec) is None
    assert hub.check_eligibility(spec) == []


def test_unknown_model_type_is_refused(make_info, libraries):
    spec = spec_of(make_info, config={"model_type": "brand_new_arch"})
    reason = (
        "model type 'brand_new_arch' is not supported by transformers "
        "5.24.1 in the loader image"
    )
    assert compat.unsupported_reason(spec) == reason
    assert hub.check_eligibility(spec) == [reason]


def test_sentence_transformers_use_the_transformers_list(make_info, libraries):
    spec = spec_of(
        make_info,
        library_name="sentence-transformers",
        pipeline_tag="sentence-similarity",
        config={"model_type": "brand_new_arch"},
    )
    assert "transformers 5.24.1" in compat.unsupported_reason(spec)


def test_timm_architecture_from_config_or_name(make_info, libraries):
    image = {"library_name": "timm", "pipeline_tag": "image-classification"}
    known = spec_of(make_info, id="timm/resnet50.a1_in1k", **image)
    assert compat.timm_architecture(known) == "resnet50"
    assert compat.unsupported_reason(known) is None

    unknown = spec_of(make_info, id="timm/fancynet_xl.in1k", **image)
    assert compat.unsupported_reason(unknown) == (
        "timm architecture 'fancynet_xl' is not supported by timm 1.0.31 "
        "in the loader image"
    )
    # the config's "architecture" wins over the name
    configured = spec_of(
        make_info,
        id="someone/my-model",
        config={"architecture": "vit_base_patch16_224"},
        **image,
    )
    assert compat.timm_architecture(configured) == "vit_base_patch16_224"
    assert compat.unsupported_reason(configured) is None


def test_cannot_tell_means_no_reason(make_info, libraries):
    # no model type in the config, or a timm model outside the timm org
    assert compat.unsupported_reason(spec_of(make_info, config={})) is None
    other = spec_of(make_info, id="me/model", library_name="timm")
    assert compat.unsupported_reason(other) is None


def test_without_the_libraries_nothing_is_checked(make_info):
    # conftest: no library installed
    spec = spec_of(make_info, config={"model_type": "brand_new_arch"})
    assert compat.unsupported_reason(spec) is None


def test_published_table_is_used_when_given(make_info):
    table = {"transformers": "5.24.1", "model_types": ["bert"]}
    spec = spec_of(make_info, config={"model_type": "vit"})
    assert "model type 'vit'" in compat.unsupported_reason(spec, table)


def test_supported_table_file(libraries, tmp_path):
    path = tmp_path / "supported_model_types.json"
    compat.write_supported_table(path)
    table = json.loads(path.read_text())
    assert table["transformers"] == "5.24.1"
    assert table["model_types"] == ["bert", "distilbert", "tapas", "vit"]
    assert table["timm"] == "1.0.31"
    assert table["timm_architectures"] == ["resnet50", "vit_base_patch16_224"]
    assert table["generated"]


def test_no_table_without_transformers(tmp_path):
    with pytest.raises(RuntimeError, match="transformers is not installed"):
        compat.write_supported_table(tmp_path / "s.json")


class TwoModelHub:
    """Lists two text-classification models; the Hub's API, much reduced."""

    def __init__(self, infos):
        self.infos = {info.id: info for info in infos}

    def list_models(self, **kwargs):
        return iter(self.infos.values())

    def model_info(self, model_id, **kwargs):
        return self.infos[model_id]


def test_catalogue_skips_unknown_architectures(make_info, libraries):
    api = TwoModelHub(
        [
            make_info(id="a/known", config={"model_type": "bert"}),
            make_info(id="a/new", config={"model_type": "brand_new_arch"}),
        ]
    )
    eligible, rejected = filter_models.filter_task(
        api, "text-classification", 5
    )
    assert [spec.model_id for spec in eligible] == ["a/known"]
    assert "brand_new_arch" in rejected["a/new"][0]
