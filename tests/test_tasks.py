"""Tests for the task adapters, with fake pipelines that return what the
real transformers pipelines return for one input.
"""

import base64
import io
import json
import types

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
        assert spec.input_kind in (tasks.IMAGE, tasks.AUDIO, tasks.VIDEO, tasks.TEXT)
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


def test_zero_shot_image_classification_splits_labels():
    out = [{"label": "cat", "score": 0.9}, {"label": "dog", "score": 0.1}]
    result, kwargs = run(
        "zero-shot-image-classification",
        lambda d, **k: out,
        candidate_labels=" cat, dog ,,",
    )
    assert result == out
    assert kwargs == {"candidate_labels": ["cat", "dog"]}
    _, kwargs = run(
        "zero-shot-image-classification",
        lambda d, **k: out,
        candidate_labels="cat",
        hypothesis_template="a photo of a {}.",
    )
    assert kwargs["hypothesis_template"] == "a photo of a {}."


def test_zero_shot_needs_labels():
    with pytest.raises(ValueError):
        run("zero-shot-image-classification", lambda d, **k: [])


def test_zero_shot_object_detection():
    out = [
        {
            "score": 0.5,
            "label": "cat",
            "box": {"xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4},
        }
    ]
    result, kwargs = run(
        "zero-shot-object-detection",
        lambda d, **k: out,
        candidate_labels="cat, remote",
    )
    assert result == out
    assert kwargs == {"candidate_labels": ["cat", "remote"], "threshold": 0.1}
    _, kwargs = run(
        "zero-shot-object-detection",
        lambda d, **k: out,
        candidate_labels="cat",
        top_k=3,
    )
    assert kwargs["top_k"] == 3


def test_zero_shot_audio_classification():
    out = [{"label": "dog barking", "score": 0.7}]
    result, kwargs = run(
        "zero-shot-audio-classification",
        lambda d, **k: out,
        data=b"RIFF",
        candidate_labels="dog barking, rain",
    )
    assert result == out
    assert kwargs == {"candidate_labels": ["dog barking", "rain"]}


def test_depth_estimation_returns_image_and_stats():
    depth = Image.new("L", (4, 3), 128)
    predicted = np.array([[1.0, 3.0]], dtype="float32")
    result, kwargs = run(
        "depth-estimation",
        lambda d, **k: {"depth": depth, "predicted_depth": predicted},
    )
    assert kwargs == {}
    assert (result["depth_image"]["width"], result["depth_image"]["height"]) == (
        4,
        3,
    )
    stats = result["predicted_depth"]
    assert stats["shape"] == [1, 2]
    assert (stats["min"], stats["max"], stats["mean"]) == (1.0, 3.0, 2.0)


def test_image_feature_extraction_pooling():
    patches = [[[1.0, 2.0], [3.0, 4.0]]]  # batch, patches, dimensions
    result, _ = run("image-feature-extraction", lambda d, **k: patches)
    assert result == {"pooling": "mean", "shape": [2], "embedding": [2.0, 3.0]}
    result, _ = run(
        "image-feature-extraction", lambda d, **k: patches, pooling="none"
    )
    assert result["shape"] == [2, 2]


def test_sentence_similarity_needs_its_backend():
    with pytest.raises(ValueError):
        run("sentence-similarity", lambda d, **k: [])


def test_task_options_keep_declared_values_only():
    options = {"top_k": 2, "candidate_labels": "", "accept": "x", "foo": None}
    assert tasks.task_options("image-classification", options) == {"top_k": 2}


def test_table_question_answering_reads_csv():
    out = [{"answer": "545000", "coordinates": [(0, 1)], "cells": ["545000"]}]
    seen = {}

    def pipe(table=None, query=None):
        seen.update(table=table, query=query)
        return out

    result = tasks.run_task(
        "table-question-answering",
        pipe,
        "How many people live in Lisbon?",
        {"table": "City, Population\nLisbon,545000\n\nPorto,232000\n"},
    )
    assert seen["table"] == {
        "City": ["Lisbon", "Porto"],
        "Population": ["545000", "232000"],
    }
    assert seen["query"] == "How many people live in Lisbon?"
    assert result[0]["answer"] == "545000"


@pytest.mark.parametrize(
    "table, message",
    [("", "CSV"), ("a,b", "CSV"), ("a,b\n1,2,3", "Line 2")],
)
def test_table_must_be_valid_csv(table, message):
    with pytest.raises(ValueError, match=message):
        tasks.parse_table(table)


def test_document_question_answering():
    out = [{"answer": "42.00", "score": 0.9, "start": 3, "end": 3}]
    seen = {}

    def pipe(image=None, question=None, top_k=None):
        seen.update(image=image, question=question, top_k=top_k)
        return out

    result = tasks.run_task(
        "document-question-answering",
        pipe,
        "IMG",
        {"question": "What is the total?"},
    )
    assert seen == {"image": "IMG", "question": "What is the total?", "top_k": 1}
    assert result == out


def test_text_to_audio_returns_a_wav():
    import wave

    wave_in = np.sin(np.linspace(0, 100, 1600)).astype("float32")
    result, _ = run(
        "text-to-audio",
        lambda d, **k: {"audio": wave_in, "sampling_rate": 16000},
    )
    assert result["format"] == "wav"
    assert result["duration_s"] == 0.1
    data = base64.b64decode(result["data"])
    with wave.open(io.BytesIO(data)) as file:
        assert file.getframerate() == 16000
        assert file.getnframes() == 1600
        assert file.getnchannels() == 1


def test_audio_to_json_stereo_and_clipping():
    stereo = np.full((2, 10), 2.0, dtype="float32")  # channels first
    result = tasks.audio_to_json(stereo, 8000)
    assert result["channels"] == 2
    import wave

    with wave.open(io.BytesIO(base64.b64decode(result["data"]))) as file:
        frames = np.frombuffer(file.readframes(10), dtype="<i2")
    assert frames.max() == 32767


class ChatProcessor:
    chat_template = "{{ messages }}"


def test_image_text_to_text_with_a_chat_model():
    calls = []

    def pipe(**kwargs):
        calls.append(kwargs)
        return [{"generated_text": "A cat on a sofa."}]

    pipe.processor = ChatProcessor()
    result = tasks.run_task(
        "image-text-to-text", pipe, "IMG", {"prompt": "What is this?"}
    )
    assert result == {"generated_text": "A cat on a sofa."}
    message = calls[0]["text"][0]
    assert message["role"] == "user"
    assert message["content"][0] == {"type": "image", "image": "IMG"}
    assert message["content"][1]["text"] == "What is this?"
    assert calls[0]["max_new_tokens"] == 128
    assert calls[0]["return_full_text"] is False


def test_image_text_to_text_without_chat_template():
    calls = []

    def pipe(**kwargs):
        calls.append(kwargs)
        return [[{"generated_text": [{"role": "assistant", "content": "Hi"}]}]]

    result = tasks.run_task(
        "image-text-to-text", pipe, "IMG", {"max_new_tokens": 5}
    )
    assert result == {"generated_text": "Hi"}
    assert calls[0]["images"] == "IMG"
    assert calls[0]["text"] == "Describe this image."
    assert calls[0]["max_new_tokens"] == 5


def test_video_classification():
    labels = [{"label": "dancing", "score": 0.8}]
    result, kwargs = run(
        "video-classification", lambda d, **k: labels, data="/tmp/v.mp4"
    )
    assert result == labels
    assert kwargs == {"top_k": 5}


def test_mask_generation_keeps_the_best_masks():
    masks = [np.zeros((3, 4), dtype=bool) for _ in range(3)]
    masks[1][0, 0] = True
    out = {"masks": masks, "scores": np.array([0.90, 0.99, 0.95])}
    result, kwargs = run("mask-generation", lambda d, **k: out, top_k=2)
    assert kwargs == {"points_per_batch": 64, "pred_iou_thresh": 0.88}
    assert result["total_masks"] == 3
    assert [m["score"] for m in result["masks"]] == pytest.approx([0.99, 0.95])
    png = base64.b64decode(result["masks"][0]["mask"]["data"])
    image = Image.open(io.BytesIO(png))
    assert image.size == (4, 3) and image.getpixel((0, 0)) == 255


def test_video_frames_from_frames_per_clip():
    """V-JEPA 2 configs have frames_per_clip instead of num_frames."""
    seen = {}

    def pipe(video, **kwargs):
        seen.update(kwargs)
        return [{"label": "x", "score": 1.0}]

    pipe.model = types.SimpleNamespace(
        config=types.SimpleNamespace(frames_per_clip=16)
    )
    tasks.run_task("video-classification", pipe, "/v.mp4", {})
    assert seen == {"top_k": 5, "num_frames": 16}

    pipe.model.config = types.SimpleNamespace(num_frames=8)
    seen.clear()
    tasks.run_task("video-classification", pipe, "/v.mp4", {})
    assert seen == {"top_k": 5}  # the pipeline reads num_frames itself
