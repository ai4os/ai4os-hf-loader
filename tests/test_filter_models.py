"""Tests for the catalogue builder, with a fake Hub client."""

import json
import types

import pytest

from hfloader import config, filter_models


class FakeApi:
    """Stands in for `huggingface_hub.HfApi`.

    Like the Hub, it lists the models of a task by downloads, highest
    first. `unsupported` names keyword arguments this "version" rejects.
    """

    def __init__(self, infos, unsupported=()):
        self.infos = {info.id: info for info in infos}
        self.unsupported = unsupported
        self.list_calls = []
        self.info_calls = []
        self.fail_next = []  # errors to raise on the next model_info calls

    def list_models(self, **kwargs):
        for name in self.unsupported:
            if name in kwargs:
                raise TypeError(f"unexpected keyword argument '{name}'")
        self.list_calls.append(kwargs)
        models = [
            info
            for info in self.infos.values()
            if info.pipeline_tag == kwargs["pipeline_tag"]
        ]
        models.sort(key=lambda info: info.downloads, reverse=True)
        return iter(models[: kwargs["limit"]])

    def model_info(self, model_id, files_metadata=False, **kwargs):
        assert files_metadata
        self.info_calls.append(model_id)
        if self.fail_next:
            raise self.fail_next.pop(0)
        info = self.infos[model_id]
        if getattr(info, "broken", False):
            raise OSError("404")
        return info


def many(make_info, count, prefix="ok", **overrides):
    """`count` models, the first one the most downloaded."""
    return [
        make_info(id=f"{prefix}/m{i}", downloads=100_000 - i, **overrides)
        for i in range(count)
    ]


def test_filter_task_keeps_most_downloaded_eligible(make_info):
    api = FakeApi(
        [
            make_info(id="a/small", downloads=10),
            make_info(id="a/big", downloads=1000),
            make_info(id="a/medium", downloads=100),
            make_info(id="a/agpl", downloads=5000, tags=["license:agpl-3.0"]),
            make_info(id="a/gone", downloads=4000, broken=True),
            make_info(id="a/vision", pipeline_tag="image-classification"),
        ]
    )
    eligible, rejected = filter_models.filter_task(
        api, "text-classification", per_task=2
    )
    assert [spec.model_id for spec in eligible] == ["a/big", "a/medium"]
    assert "agpl-3.0" in rejected["a/agpl"][0]
    assert "could not be read" in rejected["a/gone"][0]
    assert "a/small" not in api.info_calls  # quota reached before it
    assert api.list_calls[0] == {
        "pipeline_tag": "text-classification",
        "sort": "downloads",
        "direction": -1,
        "limit": filter_models.DEFAULT_MAX_CANDIDATES,
    }


def test_scans_past_many_ineligible_models(make_info):
    """Regression: 72 of the 100 most downloaded image classifiers of the
    Hub are timm models, which used to exhaust a fixed pool."""
    timm = many(make_info, 300, prefix="timm", library_name="timm")
    good = [make_info(id=f"ok/m{i}", downloads=100 - i) for i in range(30)]
    api = FakeApi(timm + good)
    eligible, rejected = filter_models.filter_task(
        api, "text-classification", per_task=25
    )
    assert len(eligible) == 25
    assert len(rejected) == 300
    # timm models are skipped without a metadata request each
    assert not [m for m in api.info_calls if m.startswith("timm/")]


def test_per_task_zero_keeps_every_eligible_model(make_info):
    good = many(make_info, 700)
    gated = many(make_info, 40, prefix="gated", gated="auto")
    api = FakeApi(good + gated)
    eligible, rejected = filter_models.filter_task(
        api, "text-classification", per_task=0
    )
    assert len(eligible) == 700  # more than the default 500 candidates
    assert len(rejected) == 40
    assert api.list_calls[0]["limit"] is None


def test_per_task_zero_with_explicit_cap(make_info):
    api = FakeApi(many(make_info, 50))
    eligible, _ = filter_models.filter_task(
        api, "text-classification", per_task=0, max_candidates=20
    )
    assert len(eligible) == 20


def test_max_candidates_bounds_the_scan(make_info):
    api = FakeApi(many(make_info, 50, gated="auto"))
    eligible, rejected = filter_models.filter_task(
        api, "text-classification", per_task=5, max_candidates=20
    )
    assert eligible == [] and len(rejected) == 20


def test_max_candidates_zero_means_no_limit(make_info):
    api = FakeApi(many(make_info, 600, gated="auto") + many(make_info, 3))
    eligible, _ = filter_models.filter_task(
        api, "text-classification", per_task=3, max_candidates=0
    )
    assert len(eligible) == 3


def test_precheck_saves_requests_but_assumes_nothing(make_info):
    """Certain rejections need no metadata request; fields the listing
    does not have are checked on the full metadata."""
    listing_only = types.SimpleNamespace(
        id="a/bare", pipeline_tag="text-classification", downloads=1
    )
    assert filter_models._precheck(listing_only, "text-classification") == []

    api = FakeApi(
        [
            make_info(id="a/nc", tags=["license:cc-by-nc-4.0"]),
            make_info(id="a/code", tags=["custom_code", "license:mit"]),
            make_info(id="a/gated", gated="manual"),
            make_info(id="a/pickle", siblings=[]),  # needs the file list
        ]
    )
    eligible, rejected = filter_models.filter_task(
        api, "text-classification", per_task=0
    )
    assert eligible == []
    assert api.info_calls == ["a/pickle"]
    assert "no safetensors" in rejected["a/pickle"][0]
    assert len(rejected) == 4


def test_waits_when_rate_limited(make_info, monkeypatch):
    pauses = []
    monkeypatch.setattr(filter_models, "_sleep", pauses.append)

    def too_many(retry_after=None):
        err = OSError("429 Too Many Requests")
        headers = {"Retry-After": retry_after} if retry_after else {}
        err.response = types.SimpleNamespace(status_code=429, headers=headers)
        return err

    api = FakeApi([make_info()])
    api.fail_next = [too_many("7"), too_many()]
    eligible, rejected = filter_models.filter_task(
        api, "text-classification", per_task=0
    )
    assert len(eligible) == 1 and rejected == {}
    assert pauses == [7.0, filter_models.RATE_LIMIT_PAUSE_S]

    # gives up after the retries and reports the model
    api = FakeApi([make_info()])
    api.fail_next = [too_many()] * (filter_models.RATE_LIMIT_RETRIES + 1)
    eligible, rejected = filter_models.filter_task(
        api, "text-classification", per_task=0
    )
    assert eligible == []
    assert "could not be read" in rejected["acme/tiny-model"][0]


def test_new_hub_client_without_direction(make_info):
    api = FakeApi([make_info()], unsupported=("direction",))
    eligible, _ = filter_models.filter_task(api, "text-classification", 5)
    assert len(eligible) == 1
    assert "direction" not in api.list_calls[0]


def test_timm_models_are_listed(make_info):
    image = {"pipeline_tag": "image-classification"}
    api = FakeApi(
        [make_info(**image), make_info(id="timm/x", library_name="timm", **image)]
    )
    eligible, _ = filter_models.filter_task(api, "image-classification", 5)
    assert len(eligible) == 2


def test_library_can_be_turned_off(make_info, monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_LIBRARIES", frozenset({"transformers"}))
    image = {"pipeline_tag": "image-classification"}
    api = FakeApi(
        [make_info(**image), make_info(id="timm/x", library_name="timm", **image)]
    )
    eligible, _ = filter_models.filter_task(api, "image-classification", 5)
    assert len(eligible) == 1


def test_default_library_serves_the_task():
    assert filter_models._default_library("image-classification") == "transformers"
    assert (
        filter_models._default_library("sentence-similarity")
        == "sentence-transformers"
    )


def test_summarise_groups_reasons():
    rejected = {
        "a": ["library 'timm' is not allowed"],
        "b": ["library 'timm' is not allowed", "x"],
        "c": ["the weights are 6.0 GB, the limit is 5 GB"],
        "d": ["the weights are 9.5 GB, the limit is 5 GB"],
    }
    assert filter_models.summarise(rejected)[:2] == [
        ("library 'timm' is not allowed", 2),
        ("the weights are N GB, the limit is N GB", 2),
    ]


def test_build_catalogue_saves_after_every_task(make_info, tmp_path):
    api = FakeApi(
        [
            make_info(id="a/text"),
            make_info(id="a/vision", pipeline_tag="image-classification"),
        ]
    )
    saved = []
    catalogue, rejected = filter_models.build_catalogue(
        api,
        ["text-classification", "image-classification"],
        per_task=0,
        checkpoint=lambda cat, rej: saved.append(sorted(cat)),
    )
    assert saved == [["a/text"], ["a/text", "a/vision"]]
    assert sorted(catalogue) == ["a/text", "a/vision"]
    assert rejected == {}
    path = tmp_path / "out.json"
    filter_models._write_json(path, catalogue)
    entry = json.loads(path.read_text())["a/vision"]
    assert entry["task"] == "image-classification"
    assert entry["source"] == "https://huggingface.co/a/vision"


def test_main_rejects_negative_numbers():
    with pytest.raises(SystemExit):
        filter_models.main(["--per-task", "-1"])


# --- curated collections ----------------------------------------------------
class CollectionApi(FakeApi):
    """FakeApi with collections, and a count of the light metadata reads."""

    def __init__(self, infos, collections):
        super().__init__(infos)
        self.collections = collections
        self.light_calls = []

    def get_collection(self, slug):
        items = [
            types.SimpleNamespace(item_id=item_id, item_type=kind, note=note)
            for item_id, kind, note in self.collections[slug]
        ]
        return types.SimpleNamespace(items=items)

    def model_info(self, model_id, files_metadata=False, **kwargs):
        if not files_metadata:
            self.light_calls.append(model_id)
            info = self.infos[model_id]
            if getattr(info, "broken", False):
                raise OSError("404")
            return info
        return super().model_info(model_id, files_metadata, **kwargs)


def test_collection_checks_only_its_models(make_info):
    api = CollectionApi(
        [
            make_info(id="uc/text"),
            make_info(id="uc/agpl", tags=["license:agpl-3.0"]),
            make_info(id="other/not-in-collection"),
        ],
        {
            "fluid-ai/uc": [
                ("uc/text", "model", "UC4: variable discovery"),
                ("uc/agpl", "model", "UC8"),
                ("some/dataset", "dataset", ""),
            ]
        },
    )
    catalogue, rejected = filter_models.filter_collection(api, ["fluid-ai/uc"])
    assert list(catalogue) == ["uc/text"]
    assert catalogue["uc/text"]["note"] == "UC4: variable discovery"
    assert catalogue["uc/text"]["sha"] == api.infos["uc/text"].sha
    assert "agpl-3.0" in rejected["uc/agpl"][0]
    assert "other/not-in-collection" not in api.info_calls
    assert "some/dataset" not in api.light_calls  # only models are checked
    assert api.list_calls == []  # the Hub listing is never used


def test_collection_reuses_unchanged_models(make_info):
    info = make_info(id="uc/text")
    api = CollectionApi([info], {"c": [("uc/text", "model", "new note")]})
    previous = {
        "uc/text": {"model_id": "uc/text", "sha": info.sha, "note": "old"}
    }
    catalogue, _ = filter_models.filter_collection(api, ["c"], previous)
    assert api.info_calls == []  # no full metadata read
    assert catalogue["uc/text"]["note"] == "new note"


def test_collection_rechecks_a_new_commit(make_info):
    api = CollectionApi(
        [make_info(id="uc/text")], {"c": [("uc/text", "model", "")]}
    )
    previous = {"uc/text": {"model_id": "uc/text", "sha": "an-old-commit"}}
    catalogue, _ = filter_models.filter_collection(api, ["c"], previous)
    assert api.info_calls == ["uc/text"]
    assert catalogue["uc/text"]["sha"] == api.infos["uc/text"].sha


def test_collection_unreachable_and_duplicate_models(make_info):
    api = CollectionApi(
        [make_info(id="uc/gone", broken=True), make_info(id="uc/text")],
        {
            "a": [("uc/gone", "model", ""), ("uc/text", "model", "")],
            "b": [("uc/text", "model", "")],
        },
    )
    catalogue, rejected = filter_models.filter_collection(api, ["a", "b"])
    assert list(catalogue) == ["uc/text"]
    assert "could not be read" in rejected["uc/gone"][0]
    assert api.light_calls.count("uc/text") == 1


def test_main_collection_mode(make_info, tmp_path, monkeypatch):
    api = CollectionApi(
        [make_info(id="uc/text")], {"c": [("uc/text", "model", "UC1")]}
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        types.SimpleNamespace(HfApi=lambda token=None: api),
    )
    out, rej = tmp_path / "models.json", tmp_path / "rejected.json"
    code = filter_models.main(
        ["--collection", "c", "--output", str(out), "--rejected", str(rej)]
    )
    assert code == 0
    assert json.loads(out.read_text())["uc/text"]["note"] == "UC1"
    assert json.loads(rej.read_text()) == {}


def test_text_to_speech_models_are_listed_as_text_to_audio(make_info):
    api = FakeApi(
        [
            make_info(id="a/music", pipeline_tag="text-to-audio"),
            make_info(id="a/voice", pipeline_tag="text-to-speech"),
        ]
    )
    eligible, _ = filter_models.filter_task(api, "text-to-audio", 5)
    assert sorted(spec.model_id for spec in eligible) == ["a/music", "a/voice"]
    assert all(spec.task == "text-to-audio" for spec in eligible)
    assert [call["pipeline_tag"] for call in api.list_calls] == [
        "text-to-audio",
        "text-to-speech",
    ]
