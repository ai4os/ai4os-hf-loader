"""Task adapters: one small adapter per supported Hugging Face task.

``transformers.pipeline`` already gives every model of a task the same
call interface. What still differs from task to task is

* the kind of input (an image file, an audio file or a text),
* the options a user may set, and
* the shape of the result.

Each :class:`TaskSpec` below describes those three things for one task.
The API layer turns ``TaskSpec.params`` into the web form, and
:func:`run_task` calls the pipeline and returns plain JSON data.

To support a new task, add one adapter function and one entry in
``TASKS``. Nothing else has to change.
"""

import base64
import io
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

IMAGE = "image"
AUDIO = "audio"
TEXT = "text"


@dataclass(frozen=True)
class Param:
    """One user option of a task (rendered as a field in the web form)."""

    name: str
    kind: str  # "int", "float", "str" or "bool"
    default: Any
    description: str
    required: bool = False
    choices: Optional[Tuple[Any, ...]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None


@dataclass(frozen=True)
class TaskSpec:
    """How to serve one Hugging Face task."""

    name: str
    input_kind: str  # IMAGE, AUDIO or TEXT
    description: str
    run: Callable[..., Any]
    params: Tuple[Param, ...] = ()
    data_type: str = "Other"  # value for the AI4EOSC `data-type` list


# --- Result conversion ----------------------------------------------------
def image_to_json(image):
    """Encode a PIL image (e.g. a segmentation mask) as a base64 PNG."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {
        "format": "png",
        "encoding": "base64",
        "width": image.size[0],
        "height": image.size[1],
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def to_jsonable(obj):
    """Convert a pipeline result into plain JSON data.

    Pipelines return numpy/torch scalars and arrays and PIL images mixed
    into lists and dicts. None of them can be serialised by the API.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(value) for value in obj]
    if hasattr(obj, "save") and hasattr(obj, "size"):  # PIL image
        return image_to_json(obj)
    if hasattr(obj, "tolist"):  # numpy / torch scalar or array
        return to_jsonable(obj.tolist())
    if hasattr(obj, "item"):
        return to_jsonable(obj.item())
    return str(obj)


def _records(result):
    """Return a result as a flat list of dicts.

    Depending on the pipeline, its version and the options used, a single
    input gives ``{...}``, ``[{...}]`` or ``[[{...}]]``.
    """
    while (
        isinstance(result, (list, tuple))
        and len(result) == 1
        and isinstance(result[0], (list, tuple))
    ):
        result = result[0]
    if isinstance(result, dict):
        return [result]
    return list(result)


# --- Adapters -------------------------------------------------------------
def _image_classification(pipe, image, top_k=5):
    return _records(pipe(image, top_k=top_k))


def _object_detection(pipe, image, threshold=0.5):
    return _records(pipe(image, threshold=threshold))


def _image_segmentation(pipe, image, threshold=0.9):
    return _records(pipe(image, threshold=threshold))


def _text_classification(pipe, text, top_k=5):
    return _records(pipe(text, top_k=top_k, truncation=True))


def _token_classification(pipe, text, aggregation_strategy="simple"):
    return _records(pipe(text, aggregation_strategy=aggregation_strategy))


def _fill_mask(pipe, text, top_k=5):
    mask_token = getattr(getattr(pipe, "tokenizer", None), "mask_token", None)
    if mask_token and mask_token not in text:
        raise ValueError(
            f"The text must contain the mask token '{mask_token}'."
        )
    return _records(pipe(text, top_k=top_k))


def _zero_shot_classification(
    pipe, text, candidate_labels="", multi_label=False
):
    labels = [label.strip() for label in candidate_labels.split(",")]
    labels = [label for label in labels if label]
    if not labels:
        raise ValueError(
            "Give at least one candidate label (comma separated)."
        )
    result = pipe(text, candidate_labels=labels, multi_label=multi_label)
    if isinstance(result, (list, tuple)):
        result = result[0]
    return [
        {"label": label, "score": score}
        for label, score in zip(result["labels"], result["scores"])
    ]


def _feature_extraction(pipe, text, pooling="mean"):
    import numpy as np

    result = pipe(text, tokenize_kwargs={"truncation": True})
    tokens = np.asarray(to_jsonable(result), dtype="float32")
    while tokens.ndim > 2:  # drop the batch dimension
        tokens = tokens[0]
    if pooling == "none":
        return {
            "pooling": "none",
            "shape": list(tokens.shape),
            "embeddings": tokens.tolist(),
        }
    embedding = tokens.mean(axis=0) if tokens.ndim == 2 else tokens
    return {
        "pooling": "mean",
        "shape": list(embedding.shape),
        "embedding": embedding.tolist(),
    }


def _automatic_speech_recognition(
    pipe, audio, return_timestamps=False, chunk_length_s=30.0
):
    kwargs = {}
    if chunk_length_s:
        kwargs["chunk_length_s"] = chunk_length_s
    if return_timestamps:
        # CTC models (wav2vec2, HuBERT...) need "word" or "char";
        # Whisper-like models take True.
        is_ctc = str(getattr(pipe, "type", "")).startswith("ctc")
        kwargs["return_timestamps"] = "word" if is_ctc else True
    return pipe(audio, **kwargs)


def _audio_classification(pipe, audio, top_k=5):
    return _records(pipe(audio, top_k=top_k))


_TOP_K = Param(
    name="top_k",
    kind="int",
    default=5,
    description="How many of the highest scoring labels to return.",
    minimum=1,
)

TASKS = {
    spec.name: spec
    for spec in (
        TaskSpec(
            name="image-classification",
            input_kind=IMAGE,
            description="Assign labels to an image.",
            run=_image_classification,
            params=(_TOP_K,),
            data_type="Image",
        ),
        TaskSpec(
            name="object-detection",
            input_kind=IMAGE,
            description="Find objects in an image (label, score, box).",
            run=_object_detection,
            params=(
                Param(
                    name="threshold",
                    kind="float",
                    default=0.5,
                    description="Lowest score a detection must have.",
                    minimum=0.0,
                    maximum=1.0,
                ),
            ),
            data_type="Image",
        ),
        TaskSpec(
            name="image-segmentation",
            input_kind=IMAGE,
            description=(
                "Segment an image. Every segment has a label and a mask, "
                "returned as a base64 encoded PNG."
            ),
            run=_image_segmentation,
            params=(
                Param(
                    name="threshold",
                    kind="float",
                    default=0.9,
                    description="Lowest score a segment must have.",
                    minimum=0.0,
                    maximum=1.0,
                ),
            ),
            data_type="Image",
        ),
        TaskSpec(
            name="text-classification",
            input_kind=TEXT,
            description="Assign labels to a text (e.g. sentiment).",
            run=_text_classification,
            params=(_TOP_K,),
            data_type="Text",
        ),
        TaskSpec(
            name="token-classification",
            input_kind=TEXT,
            description="Label the words of a text (e.g. named entities).",
            run=_token_classification,
            params=(
                Param(
                    name="aggregation_strategy",
                    kind="str",
                    default="simple",
                    description=(
                        "How to merge sub-word tokens into entities. "
                        "'none' returns every token."
                    ),
                    choices=("none", "simple", "first", "average", "max"),
                ),
            ),
            data_type="Text",
        ),
        TaskSpec(
            name="fill-mask",
            input_kind=TEXT,
            description=(
                "Predict the masked word of a text. The text must contain "
                "the mask token of the model (see the metadata)."
            ),
            run=_fill_mask,
            params=(_TOP_K,),
            data_type="Text",
        ),
        TaskSpec(
            name="zero-shot-classification",
            input_kind=TEXT,
            description="Classify a text into labels you choose yourself.",
            run=_zero_shot_classification,
            params=(
                Param(
                    name="candidate_labels",
                    kind="str",
                    default=None,
                    description="Comma separated labels, e.g. 'sea, land'.",
                    required=True,
                ),
                Param(
                    name="multi_label",
                    kind="bool",
                    default=False,
                    description="Allow more than one label to be true.",
                ),
            ),
            data_type="Text",
        ),
        TaskSpec(
            name="feature-extraction",
            input_kind=TEXT,
            description="Turn a text into an embedding vector.",
            run=_feature_extraction,
            params=(
                Param(
                    name="pooling",
                    kind="str",
                    default="mean",
                    description=(
                        "'mean' returns one vector for the text, 'none' "
                        "returns one vector per token."
                    ),
                    choices=("mean", "none"),
                ),
            ),
            data_type="Text",
        ),
        TaskSpec(
            name="automatic-speech-recognition",
            input_kind=AUDIO,
            description="Transcribe an audio file.",
            run=_automatic_speech_recognition,
            params=(
                Param(
                    name="return_timestamps",
                    kind="bool",
                    default=False,
                    description="Also return the time of each chunk/word.",
                ),
                Param(
                    name="chunk_length_s",
                    kind="float",
                    default=30.0,
                    description=(
                        "Split long audio into chunks of this many "
                        "seconds. 0 disables chunking."
                    ),
                    minimum=0.0,
                ),
            ),
            data_type="Audio",
        ),
        TaskSpec(
            name="audio-classification",
            input_kind=AUDIO,
            description="Assign labels to an audio file.",
            run=_audio_classification,
            params=(_TOP_K,),
            data_type="Audio",
        ),
    )
}

SUPPORTED_TASKS = tuple(TASKS)


def run_task(task, pipe, data, options):
    """Run `pipe` on `data` with the user `options` of the task.

    Options that the task does not declare are ignored, options that are
    missing or None fall back to the default of the adapter.
    """
    spec = TASKS[task]
    kwargs = {
        param.name: options[param.name]
        for param in spec.params
        if options.get(param.name) is not None
    }
    return to_jsonable(spec.run(pipe, data, **kwargs))
