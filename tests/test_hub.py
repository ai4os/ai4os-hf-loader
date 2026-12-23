"""Tests for the model metadata and the eligibility rules."""

import json
import types

import pytest

from hfloader import config, hub


def reasons_for(make_info, **overrides):
    return hub.check_eligibility(hub.spec_from_info(make_info(**overrides)))


def test_spec_from_info(make_info):
    spec = hub.spec_from_info(make_info())
    assert spec.model_id == "acme/tiny-model"
    assert spec.task == "text-classification"
    assert spec.license == "apache-2.0"
    assert spec.has_safetensors
    assert not spec.custom_code
    # only model.safetensors counts, not the onnx copy
    assert spec.size_bytes == 250 * 1024**2
    assert spec.url == "https://huggingface.co/acme/tiny-model"


def test_sharded_weights_are_summed(make_info):
    siblings = [
        types.SimpleNamespace(
            rfilename=f"model-0000{i}-of-00002.safetensors", size=10
        )
        for i in (1, 2)
    ]
    spec = hub.spec_from_info(make_info(siblings=siblings))
    assert spec.has_safetensors
    assert spec.size_bytes == 20


def test_unknown_size_is_none(make_info):
    siblings = [types.SimpleNamespace(rfilename="model.safetensors")]
    spec = hub.spec_from_info(make_info(siblings=siblings))
    assert spec.has_safetensors
    assert spec.size_bytes is None
    assert hub.check_eligibility(spec) == []


def test_license_from_card_data(make_info):
    info = make_info(
        tags=["transformers"],
        card_data=types.SimpleNamespace(license="MIT"),
    )
    assert hub.spec_from_info(info).license == "mit"


def test_eligible_model_has_no_reasons(make_info):
    assert reasons_for(make_info) == []


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"pipeline_tag": "text-generation"}, "not supported"),
        ({"pipeline_tag": None}, "not supported"),
        ({"library_name": "diffusers"}, "library 'diffusers' is not"),
        ({"private": True}, "private"),
        ({"disabled": True}, "disabled"),
        ({"gated": "auto"}, "gated"),
        ({"config": {"auto_map": {"AutoModel": "x.Y"}}}, "trust_remote_code"),
        (
            {"tags": ["custom_code", "license:mit"]},
            "trust_remote_code",
        ),
        ({"tags": ["transformers"]}, "declares no licence"),
        (
            {"tags": ["transformers", "license:agpl-3.0"]},
            "licence 'agpl-3.0' is not allowed",
        ),
        (
            {
                "siblings": [
                    types.SimpleNamespace(
                        rfilename="pytorch_model.bin", size=10
                    )
                ]
            },
            "no safetensors",
        ),
        (
            {
                "siblings": [
                    types.SimpleNamespace(
                        rfilename="model.safetensors", size=6 * 1024**3
                    )
                ]
            },
            "6.0 GB",
        ),
    ],
)
def test_each_rule_rejects(make_info, overrides, expected):
    reasons = reasons_for(make_info, **overrides)
    assert len(reasons) == 1
    assert expected in reasons[0]


def test_gated_allowed_with_token(make_info):
    spec = hub.spec_from_info(make_info(gated="manual"))
    assert hub.check_eligibility(spec, allow_gated=True) == []


def test_timm_and_sentence_transformers_are_allowed(make_info):
    timm = hub.spec_from_info(
        make_info(library_name="timm", pipeline_tag="image-classification")
    )
    st = hub.spec_from_info(
        make_info(
            library_name="sentence-transformers",
            pipeline_tag="sentence-similarity",
        )
    )
    assert hub.check_eligibility(timm) == []
    assert hub.check_eligibility(st) == []


def test_library_can_be_turned_off(make_info):
    spec = hub.spec_from_info(
        make_info(library_name="timm", pipeline_tag="image-classification")
    )
    only = {"transformers"}
    assert hub.check_eligibility(spec, allowed_libraries=only) == [
        "library 'timm' is not allowed"
    ]


def test_task_must_be_served_by_the_library(make_info):
    spec = hub.spec_from_info(make_info(library_name="timm"))
    assert hub.check_eligibility(spec) == [
        "task 'text-classification' is not supported for 'timm' models"
    ]


def test_library_without_backend_is_refused(make_info):
    spec = hub.spec_from_info(make_info(library_name="keras"))
    allowed = {"transformers", "keras"}
    assert hub.check_eligibility(spec, allowed_libraries=allowed) == [
        "library 'keras' is not allowed"
    ]


def test_any_licence_with_star(make_info):
    spec = hub.spec_from_info(make_info(tags=["license:agpl-3.0"]))
    assert hub.check_eligibility(spec, allowed_licenses={"*"}) == []


def test_spec_round_trip(make_info):
    spec = hub.spec_from_info(make_info())
    data = json.loads(json.dumps(spec.to_dict()))
    assert data["source"] == spec.url
    assert hub.ModelSpec.from_dict(data) == spec


def test_get_model_spec_from_hub(make_info, hub_returns):
    hub_returns(make_info())
    assert hub.get_model_spec().task == "text-classification"


def test_task_override(make_info, hub_returns, monkeypatch):
    hub_returns(make_info(pipeline_tag=None))
    monkeypatch.setattr(config, "TASK_OVERRIDE", "fill-mask")
    assert hub.get_model_spec().task == "fill-mask"


def test_missing_task_is_an_error(make_info, hub_returns):
    hub_returns(make_info(pipeline_tag=None))
    with pytest.raises(RuntimeError, match="Set HF_TASK"):
        hub.get_model_spec()


def test_unsupported_task_is_an_error(make_info, hub_returns):
    hub_returns(make_info(pipeline_tag="text-generation"))
    with pytest.raises(RuntimeError, match="not supported"):
        hub.get_model_spec()


def test_hub_down_and_nothing_known(hub_returns):
    hub_returns(OSError("no network"))
    with pytest.raises(RuntimeError, match="no network"):
        hub.get_model_spec()


def test_hub_down_uses_catalogue(make_info, hub_returns):
    spec = hub.spec_from_info(make_info())
    with open(config.FILTERED_MODELS_FILE, "w", encoding="utf-8") as file:
        json.dump({spec.model_id: spec.to_dict()}, file)
    hub_returns(OSError("no network"))
    assert hub.get_model_spec() == spec
    hub.verify_model(hub.get_model_spec())  # still eligible


def test_hub_down_with_task_is_not_verified(hub_returns, monkeypatch):
    monkeypatch.setattr(config, "TASK_OVERRIDE", "fill-mask")
    hub_returns(OSError("no network"))
    spec = hub.get_model_spec()
    assert spec.task == "fill-mask" and not spec.verified
    with pytest.raises(RuntimeError, match="cannot be checked"):
        hub.verify_model(spec)
    monkeypatch.setattr(config, "ENFORCE_ELIGIBILITY", False)
    hub.verify_model(spec)  # only warns


def test_verify_model_accepts_gated_with_token(make_info, monkeypatch):
    spec = hub.spec_from_info(make_info(gated="auto"))
    with pytest.raises(RuntimeError, match="gated"):
        hub.verify_model(spec)
    monkeypatch.setattr(config, "HF_TOKEN", "hf_xxx")
    hub.verify_model(spec)


def test_security_scan_issues_make_a_model_ineligible(make_info):
    info = make_info(
        security_repo_status={
            "scansDone": True,
            "filesWithIssues": [
                {"path": "model.safetensors", "level": "unsafe"}
            ],
        }
    )
    spec = hub.spec_from_info(info)
    assert spec.files_with_issues == ("model.safetensors",)
    reasons = hub.check_eligibility(spec)
    assert any(
        "security scan" in r and "model.safetensors" in r for r in reasons
    )


def test_clean_security_scan_is_eligible(make_info):
    info = make_info(
        security_repo_status={"scansDone": True, "filesWithIssues": []}
    )
    assert hub.check_eligibility(hub.spec_from_info(info)) == []


def test_scan_issues_survive_the_catalogue(make_info):
    spec = hub.spec_from_info(
        make_info(security_repo_status={"filesWithIssues": ["a.bin"]})
    )
    data = json.loads(json.dumps(spec.to_dict()))
    assert hub.ModelSpec.from_dict(data) == spec


def test_model_info_with_scans_falls_back_on_old_clients():
    calls = []

    class OldApi:
        def model_info(self, model_id, revision=None, files_metadata=False):
            calls.append((model_id, revision, files_metadata))
            return "info"

    assert hub.model_info_with_scans(OldApi(), "a/b") == "info"
    assert calls == [("a/b", None, True)]


@pytest.mark.parametrize(
    "entry",
    [
        # what the Hub really reports for google/vit-base-patch16-224
        {"path": "README.md", "level": "error"},
        # a scanner that could not process a weights file is not a finding
        {"path": "model.safetensors", "level": "error"},
        {"path": "model.safetensors", "level": "safe"},
        # documentation is never loaded
        {"path": "docs/card.md", "level": "unsafe"},
    ],
)
def test_scan_entries_that_are_not_findings(make_info, entry):
    info = make_info(
        security_repo_status={"scansDone": True, "filesWithIssues": [entry]}
    )
    spec = hub.spec_from_info(info)
    assert spec.files_with_issues == ()
    assert hub.check_eligibility(spec) == []


@pytest.mark.parametrize("level", ["unsafe", "caution", "UNSAFE"])
def test_scan_findings_on_loadable_files(make_info, level):
    entry = {"path": "pytorch_model.bin", "level": level}
    info = make_info(security_repo_status={"filesWithIssues": [entry]})
    assert hub.spec_from_info(info).files_with_issues == ("pytorch_model.bin",)


def test_text_to_speech_is_text_to_audio(make_info):
    spec = hub.spec_from_info(make_info(pipeline_tag="text-to-speech"))
    assert spec.task == "text-to-audio"
    assert hub.check_eligibility(spec) == []


def test_table_models_must_be_tapas(make_info):
    tapex = make_info(
        pipeline_tag="table-question-answering", config={"model_type": "bart"}
    )
    tapas = make_info(
        pipeline_tag="table-question-answering", config={"model_type": "tapas"}
    )
    assert hub.check_eligibility(hub.spec_from_info(tapex)) == [
        "only TAPAS models can answer questions on tables "
        "(this is a 'bart' model)"
    ]
    assert hub.check_eligibility(hub.spec_from_info(tapas)) == []


@pytest.mark.parametrize(
    "name",
    [
        "training_args.bin",
        "rng_state.pth",
        "rng_state_3.pth",
        "optimizer.pt",
        "scheduler.pt",
        "checkpoint-400/rng_state.pth",
        "checkpoint-120/pytorch_model.bin",
        "checkpoints/training_state.pt",
    ],
)
def test_training_leftovers_are_not_loadable(name):
    assert hub.is_training_state(name)


@pytest.mark.parametrize(
    "name", ["pytorch_model.bin", "model.safetensors", "model.pt", "config.json"]
)
def test_model_files_are_loadable(name):
    assert not hub.is_training_state(name)


def test_scan_flags_on_training_leftovers_are_ignored(make_info):
    status = {
        "filesWithIssues": [
            {"path": "training_args.bin", "level": "unsafe"},
            {"path": "checkpoint-80/rng_state.pth", "level": "unsafe"},
        ]
    }
    spec = hub.spec_from_info(make_info(security_repo_status=status))
    assert spec.files_with_issues == ()
    assert hub.check_eligibility(spec) == []
    status["filesWithIssues"].append({"path": "model.pt", "level": "unsafe"})
    spec = hub.spec_from_info(make_info(security_repo_status=status))
    assert spec.files_with_issues == ("model.pt",)
