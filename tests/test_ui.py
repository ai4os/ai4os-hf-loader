"""Tests for the web UI's calls to the API (no gradio, no server)."""

import types

import pytest

import hfloader
from hfloader import ui

TEXT_INFO = {
    "model_id": "acme/tiny-model",
    "task": "text-classification",
    "input": "text",
    "input_kind": "text",
    "options": {"top_k": {"type": "int", "default": 5}},
}
IMAGE_INFO = {**TEXT_INFO, "task": "image-classification",
              "input": "input_file", "input_kind": "image"}


class FakeSession:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def _response(self):
        return types.SimpleNamespace(
            json=lambda: self.answer, raise_for_status=lambda: None,
            text="", status_code=200,
        )

    def get(self, url, **kwargs):
        self.calls.append(("GET", url, kwargs))
        return self._response()

    def post(self, url, **kwargs):
        files = kwargs.get("files") or {}
        kwargs["files"] = {k: f.read() for k, f in files.items()}
        self.calls.append(("POST", url, kwargs))
        return self._response()


@pytest.mark.parametrize(
    "metadata",
    [
        {"model_info": TEXT_INFO},
        {"models": [{"name": "hfloader", "model_info": TEXT_INFO}]},
    ],
)
def test_model_info_is_found(metadata):
    assert ui.model_info_from(metadata) == TEXT_INFO


def test_fetch_model_info_without_model_info():
    with pytest.raises(RuntimeError):
        ui.fetch_model_info("http://api", session=FakeSession({"name": "x"}))


def test_text_request():
    session = FakeSession({"predictions": []})
    ui.call_predict(TEXT_INFO, "great", {"top_k": 3}, "http://api", session)
    method, url, kwargs = session.calls[0]
    assert (method, url) == ("POST", "http://api/predict/")
    assert kwargs["params"] == {"top_k": 3, "text": "great"}
    assert kwargs["files"] == {}


def test_file_request_and_empty_options(tmp_path):
    path = tmp_path / "cat.png"
    path.write_bytes(b"png")
    session = FakeSession({"predictions": []})
    ui.call_predict(
        IMAGE_INFO, str(path), {"top_k": None}, "http://api", session
    )
    _, _, kwargs = session.calls[0]
    assert kwargs["params"] == {}  # empty option -> task default
    assert kwargs["files"] == {"input_file": b"png"}


def test_missing_input_is_reported_not_sent():
    session = FakeSession({})
    for info, data in ((TEXT_INFO, "  "), (IMAGE_INFO, None)):
        answer = ui.call_predict(info, data, {}, "http://api", session)
        assert "error" in answer
    assert session.calls == []


def test_ui_follows_describe(make_info, hub_returns):
    """The UI reads the fields hfloader.describe() really returns."""
    hub_returns(make_info(pipeline_tag="token-classification"))
    info = hfloader.describe()
    assert info["input"] == "text" and info["input_kind"] == "text"
    option = info["options"]["aggregation_strategy"]
    assert option["choices"] == ["none", "simple", "first", "average", "max"]
    assert "acme/tiny-model" in ui.header_markdown(info)


def test_audio_file_saves_the_wav():
    import base64

    answer = {
        "predictions": {
            "format": "wav",
            "data": base64.b64encode(b"RIFFwav").decode("ascii"),
        }
    }
    path = ui.audio_file(answer)
    with open(path, "rb") as file:
        assert file.read() == b"RIFFwav"
    assert ui.audio_file({"predictions": [{"label": "x"}]}) is None
    assert ui.audio_file({"error": "boom"}) is None
