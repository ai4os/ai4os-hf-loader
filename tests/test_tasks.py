"""Tests for the task adapters, with fake pipelines that return what the
real transformers pipelines return for one input.
"""

import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from hfloader import tasks


def run(task, function, data="some input", **options):
    calls = []

    def pipe(data, **kwargs):
        calls.append(kwargs)
        return function(data, **kwargs)

    result = tasks.run_task(task, pipe, data, options)
    json.dumps(result)  # every result must be JSON serialisable
    return result, calls[-1]


def test_every_task_is_complete():
    for name, spec in tasks.TASKS.items():
        assert spec.name == name
        assert spec.input_kind in (tasks.IMAGE, tasks.AUDIO, tasks.TEXT)
        for param in spec.params:
            assert param.kind in ("int", "float", "str", "bool")
            assert param.required or param.default is not None


def test_to_jsonable_converts_numpy_and_images():
    mask = Image.new("L", (4, 3), 255)
    data = {
        "score": np.float32(0.5),
        "ids": np.arange(3),
        "flag": np.bool_(True),
        "mask": mask,
        "nested": ({"n": np.int64(7)},),
    }
    result = tasks.to_jsonable(data)
    assert result["score"] == 0.5 and isinstance(result["score"], float)
    assert result["ids"] == [0, 1, 2]
    assert result["flag"] is True
    assert result["nested"] == [{"n": 7}]
    png = base64.b64decode(result["mask"]["data"])
    assert Image.open(io.BytesIO(png)).size == (4, 3)
    assert (result["mask"]["width"], result["mask"]["height"]) == (4, 3)


def test_image_classification_defaults_and_options():
    labels = [{"label": "cat", "score": np.float32(0.9)}]
    result, kwargs = run("image-classification", lambda d, **k: labels)
    assert result == [{"label": "cat", "score": pytest.approx(0.9)}]
    assert kwargs == {"top_k": 5}
    _, kwargs = run("image-classification", lambda d, **k: labels, top_k=2)
    assert kwargs == {"top_k": 2}


def test_unknown_and_none_options_are_ignored():
    _, kwargs = run(
        "image-classification",
        lambda d, **k: [],
        top_k=None,
        input_file="x",
        accept="application/json",
    )
    assert kwargs == {"top_k": 5}


def test_object_detection():
    boxes = [
        {
            "score": 0.99,
            "label": "bird",
            "box": {"xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4},
        }
    ]
    result, kwargs = run(
        "object-detection", lambda d, **k: boxes, threshold=0.7
    )
    assert result == boxes
    assert kwargs == {"threshold": 0.7}


def test_image_segmentation_encodes_masks():
    segments = [
        {"score": None, "label": "sky", "mask": Image.new("L", (2, 2))}
    ]
    result, kwargs = run("image-segmentation", lambda d, **k: segments)
    assert kwargs == {"threshold": 0.9}
    assert result[0]["label"] == "sky" and result[0]["score"] is None
    assert result[0]["mask"]["format"] == "png"


@pytest.mark.parametrize(
    "raw",
    [
        [{"label": "POSITIVE", "score": 0.9}],  # with top_k
        [[{"label": "POSITIVE", "score": 0.9}]],  # legacy nesting
        {"label": "POSITIVE", "score": 0.9},  # single dict
    ],
)
def test_text_classification_shapes(raw):
    result, kwargs = run("text-classification", lambda d, **k: raw)
    assert result == [{"label": "POSITIVE", "score": 0.9}]
    assert kwargs == {"top_k": 5, "truncation": True}


def test_token_classification():
    entities = [
        {
            "entity_group": "PER",
            "score": np.float32(0.99),
            "word": "Ada",
            "start": 0,
            "end": 3,
        }
    ]
    result, kwargs = run("token-classification", lambda d, **k: entities)
    assert kwargs == {"aggregation_strategy": "simple"}
    assert result[0]["entity_group"] == "PER"
    assert isinstance(result[0]["score"], float)


def test_fill_mask_checks_the_mask_token():
    class Tokenizer:
        mask_token = "[MASK]"

    def pipe(data, **kwargs):
        return [{"score": 0.5, "token": 1, "token_str": "a", "sequence": "a"}]

    pipe.tokenizer = Tokenizer()
    with pytest.raises(ValueError, match=r"\[MASK\]"):
        tasks.run_task("fill-mask", pipe, "no mask here", {})
    result = tasks.run_task("fill-mask", pipe, "a [MASK] here", {"top_k": 1})
    assert result[0]["token_str"] == "a"


def test_zero_shot_classification():
    def pipe(text, candidate_labels, multi_label):
        assert candidate_labels == ["sea", "land"]
        assert multi_label is True
        return {
            "sequence": text,
            "labels": ["land", "sea"],
            "scores": [0.8, 0.2],
        }

    result, _ = run(
        "zero-shot-classification",
        lambda d, **k: pipe(d, **k),
        candidate_labels=" sea, land ,",
        multi_label=True,
    )
    assert result == [
        {"label": "land", "score": 0.8},
        {"label": "sea", "score": 0.2},
    ]


def test_zero_shot_needs_labels():
    with pytest.raises(ValueError, match="candidate label"):
        run(
            "zero-shot-classification",
            lambda d, **k: {},
            candidate_labels=" , ",
        )


def test_feature_extraction_pooling():
    tokens = [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]  # [1, 3 tokens, dim 2]
    result, kwargs = run("feature-extraction", lambda d, **k: tokens)
    assert kwargs == {"tokenize_kwargs": {"truncation": True}}
    assert result["embedding"] == [3.0, 4.0] and result["shape"] == [2]
    result, _ = run(
        "feature-extraction", lambda d, **k: tokens, pooling="none"
    )
    assert result["shape"] == [3, 2]
    assert result["embeddings"] == tokens[0]


def test_speech_recognition_timestamps_depend_on_model_type():
    def function(data, **kwargs):
        return {"text": "hello", "chunks": []}

    result, kwargs = run("automatic-speech-recognition", function)
    assert result["text"] == "hello"
    assert kwargs == {"chunk_length_s": 30.0}

    # Whisper-like model
    _, kwargs = run(
        "automatic-speech-recognition",
        function,
        return_timestamps=True,
        chunk_length_s=0.0,
    )
    assert kwargs == {"return_timestamps": True}

    # CTC model: needs "word" instead of True
    calls = []

    def ctc_pipe(data, **kwargs):
        calls.append(kwargs)
        return {"text": "hi"}

    ctc_pipe.type = "ctc"
    tasks.run_task(
        "automatic-speech-recognition",
        ctc_pipe,
        b"audio",
        {"return_timestamps": True},
    )
    assert calls[0]["return_timestamps"] == "word"


def test_audio_classification():
    labels = [{"label": "dog", "score": 0.7}]
    result, kwargs = run("audio-classification", lambda d, **k: labels)
    assert result == labels and kwargs == {"top_k": 5}
