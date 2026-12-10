"""Task adapters: one small adapter per supported Hugging Face task.

``transformers.pipeline`` already gives every model of a task the same
call interface. What still differs from task to task is

* the kind of input (an image, audio or video file, or a text),
* the options a user may set, and
* the shape of the result.

Each :class:`TaskSpec` below describes those three things for one task.
The API layer turns ``TaskSpec.params`` into the web form, and
:func:`run_task` calls the pipeline and returns plain JSON data.

To support a new task, add one adapter function and one entry in
``TASKS``. Nothing else has to change.

The adapters here run ``transformers`` pipelines. Models of other libraries
(``timm``, ``sentence-transformers``) share the same ``TaskSpec`` (input,
options, form) but are run by their backend in ``hfloader.backends``; a task
without a pipeline adapter (``run=None``) is served by those backends only.
"""

import base64
import csv
import io
import wave
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

IMAGE = "image"
AUDIO = "audio"
VIDEO = "video"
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
    input_kind: str  # IMAGE, AUDIO, VIDEO or TEXT
    description: str
    # Adapter for a transformers pipeline; None if only other backends
    # (hfloader.backends) serve the task.
    run: Optional[Callable[..., Any]] = None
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


def audio_to_json(audio, sampling_rate):
    """Encode a waveform (floats in [-1, 1]) as a base64 16-bit WAV file."""
    import numpy as np

    samples = np.asarray(audio, dtype="float32")
    if samples.ndim == 2 and samples.shape[0] < samples.shape[1]:
        samples = samples.T  # (channels, samples) -> (samples, channels)
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(int(sampling_rate))
        file.writeframes(pcm.tobytes())
    return {
        "format": "wav",
        "encoding": "base64",
        "sampling_rate": int(sampling_rate),
        "channels": channels,
        "duration_s": round(len(samples) / float(sampling_rate), 3),
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def mask_to_image(mask):
    """Turn a boolean mask (array or tensor) into a black and white image."""
    import numpy as np
    from PIL import Image

    array = np.asarray(to_jsonable(mask), dtype=bool)
    while array.ndim > 2:
        array = array[0]
    return Image.fromarray(array.astype("uint8") * 255, mode="L")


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
    return pooled(pipe(text, tokenize_kwargs={"truncation": True}), pooling)


def split_labels(candidate_labels):
    """Turn "sea, land" into ["sea", "land"]; refuse an empty list."""
    labels = [label.strip() for label in (candidate_labels or "").split(",")]
    labels = [label for label in labels if label]
    if not labels:
        raise ValueError(
            "Give at least one candidate label (comma separated)."
        )
    return labels


def pooled(vectors, pooling="mean"):
    """Mean-pool token or patch vectors, or return them all ("none")."""
    import numpy as np

    vectors = np.asarray(to_jsonable(vectors), dtype="float32")
    while vectors.ndim > 2:  # drop the batch dimension
        vectors = vectors[0]
    if pooling == "none":
        return {
            "pooling": "none",
            "shape": list(vectors.shape),
            "embeddings": vectors.tolist(),
        }
    embedding = vectors.mean(axis=0) if vectors.ndim == 2 else vectors
    return {
        "pooling": "mean",
        "shape": list(embedding.shape),
        "embedding": embedding.tolist(),
    }


def _template_kwargs(hypothesis_template):
    return {"hypothesis_template": hypothesis_template} if hypothesis_template else {}


def _zero_shot_image_classification(
    pipe, image, candidate_labels="", hypothesis_template=None
):
    return _records(
        pipe(
            image,
            candidate_labels=split_labels(candidate_labels),
            **_template_kwargs(hypothesis_template),
        )
    )


def _zero_shot_object_detection(
    pipe, image, candidate_labels="", threshold=0.1, top_k=0
):
    kwargs = {"threshold": threshold}
    if top_k:
        kwargs["top_k"] = top_k
    return _records(
        pipe(image, candidate_labels=split_labels(candidate_labels), **kwargs)
    )


def _zero_shot_audio_classification(
    pipe, audio, candidate_labels="", hypothesis_template=None
):
    return _records(
        pipe(
            audio,
            candidate_labels=split_labels(candidate_labels),
            **_template_kwargs(hypothesis_template),
        )
    )


def _depth_estimation(pipe, image):
    import numpy as np

    result = pipe(image)
    if isinstance(result, (list, tuple)):
        result = result[0]
    depth = np.asarray(to_jsonable(result["predicted_depth"]), dtype="float32")
    while depth.ndim > 2:
        depth = depth[0]
    return {
        # depth map scaled to 0-255 for display, as a base64 PNG
        "depth_image": image_to_json(result["depth"]),
        # the raw depth values are large, so only their summary is returned
        "predicted_depth": {
            "shape": list(depth.shape),
            "min": float(depth.min()),
            "max": float(depth.max()),
            "mean": float(depth.mean()),
        },
    }


def _image_feature_extraction(pipe, image, pooling="mean"):
    return pooled(pipe(image), pooling)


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


def parse_table(table):
    """Read a CSV text (first line: column names) into {column: [cells]}.

    Cells stay strings, as table question answering models expect.
    """
    rows = [row for row in csv.reader(io.StringIO((table or "").strip()))]
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise ValueError(
            "Give the table as CSV: a line of column names, then one line "
            "per row."
        )
    header = [name.strip() for name in rows[0]]
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise ValueError(
                f"Line {number} of the table has {len(row)} cells, "
                f"the header has {len(header)}."
            )
    return {
        name: [row[index].strip() for row in rows[1:]]
        for index, name in enumerate(header)
    }


def _table_question_answering(pipe, question, table=""):
    return _records(pipe(table=parse_table(table), query=question))


def _document_question_answering(pipe, image, question="", top_k=1):
    if not (question or "").strip():
        raise ValueError("Give a question about the document.")
    return _records(pipe(image=image, question=question, top_k=top_k))


def _text_to_audio(pipe, text):
    result = pipe(text)
    if isinstance(result, (list, tuple)):
        result = result[0]
    return audio_to_json(result["audio"], result["sampling_rate"])


def _generated_text(result):
    """The text a generation pipeline produced, from its various shapes."""
    records = _records(result)
    text = records[0].get("generated_text", "") if records else ""
    if isinstance(text, (list, tuple)):  # a chat: keep the last message
        text = text[-1].get("content", "") if text else ""
    return text


def _image_text_to_text(
    pipe, image, prompt="Describe this image.", max_new_tokens=128
):
    if getattr(getattr(pipe, "processor", None), "chat_template", None):
        # Chat models get the image and the prompt as one user message.
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        result = pipe(
            text=messages,
            max_new_tokens=max_new_tokens,
            return_full_text=False,
        )
    else:
        result = pipe(
            images=image,
            text=prompt,
            max_new_tokens=max_new_tokens,
            return_full_text=False,
        )
    return {"generated_text": _generated_text(result)}


def _video_classification(pipe, video, top_k=5):
    kwargs = {"top_k": top_k}
    # The pipeline reads the number of frames to sample from
    # config.num_frames; some models (e.g. V-JEPA 2) call it frames_per_clip.
    model_config = getattr(getattr(pipe, "model", None), "config", None)
    if model_config is not None and not hasattr(model_config, "num_frames"):
        frames = getattr(model_config, "frames_per_clip", None)
        if frames:
            kwargs["num_frames"] = frames
    return _records(pipe(video, **kwargs))


def _mask_generation(
    pipe, image, points_per_batch=64, pred_iou_thresh=0.88, top_k=20
):
    result = pipe(
        image,
        points_per_batch=points_per_batch,
        pred_iou_thresh=pred_iou_thresh,
    )
    scores = [float(score) for score in to_jsonable(result["scores"])]
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    if top_k:
        order = order[:top_k]
    return {
        "total_masks": len(scores),
        "masks": [
            {
                "score": scores[i],
                "mask": image_to_json(mask_to_image(result["masks"][i])),
            }
            for i in order
        ],
    }


_CANDIDATE_LABELS = Param(
    name="candidate_labels",
    kind="str",
    default=None,
    description="Comma separated labels to choose from, e.g. 'cat, dog, bird'.",
    required=True,
)
_HYPOTHESIS_TEMPLATE = Param(
    name="hypothesis_template",
    kind="str",
    default="",
    description=(
        "Optional sentence the labels are put into, with {} for the label, "
        "e.g. 'a photo of a {}.' Empty: the model's default."
    ),
)
_POOLING = Param(
    name="pooling",
    kind="str",
    default="mean",
    description=(
        "'mean' returns one vector for the input, 'none' returns one vector "
        "per token or image patch."
    ),
    choices=("mean", "none"),
)

_TOP_K = Param(
    name="top_k",
    kind="int",
    default=5,
    description="How many of the highest scoring labels to return.",
    minimum=1,
)

# Hub task names (pipeline_tag) that are another name for a task of TASKS,
# as in transformers' own TASK_ALIASES. Text-to-speech models are tagged
# "text-to-speech" on the Hub and run with the "text-to-audio" pipeline.
TASK_ALIASES = {"text-to-speech": "text-to-audio"}


def canonical_task(name):
    """The task of TASKS that a Hub task name stands for."""
    return TASK_ALIASES.get(name, name)


def hub_task_names(task):
    """Every Hub task name (pipeline_tag) of models of `task`."""
    return [task] + [alias for alias, real in TASK_ALIASES.items() if real == task]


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
        TaskSpec(
            name="zero-shot-image-classification",
            input_kind=IMAGE,
            description="Classify an image into labels you choose yourself.",
            run=_zero_shot_image_classification,
            params=(_CANDIDATE_LABELS, _HYPOTHESIS_TEMPLATE),
            data_type="Image",
        ),
        TaskSpec(
            name="zero-shot-object-detection",
            input_kind=IMAGE,
            description=(
                "Find objects of the kinds you name in an image "
                "(label, score, box)."
            ),
            run=_zero_shot_object_detection,
            params=(
                _CANDIDATE_LABELS,
                Param(
                    name="threshold",
                    kind="float",
                    default=0.1,
                    description="Lowest score a detection must have.",
                    minimum=0.0,
                    maximum=1.0,
                ),
                Param(
                    name="top_k",
                    kind="int",
                    default=0,
                    description="Keep only this many best detections (0: all).",
                    minimum=0,
                ),
            ),
            data_type="Image",
        ),
        TaskSpec(
            name="zero-shot-audio-classification",
            input_kind=AUDIO,
            description="Classify an audio file into labels you choose yourself.",
            run=_zero_shot_audio_classification,
            params=(_CANDIDATE_LABELS, _HYPOTHESIS_TEMPLATE),
            data_type="Audio",
        ),
        TaskSpec(
            name="depth-estimation",
            input_kind=IMAGE,
            description=(
                "Estimate the depth of every pixel of an image. The depth map "
                "is returned as a base64 encoded PNG, with a summary of the "
                "raw values."
            ),
            run=_depth_estimation,
            data_type="Image",
        ),
        TaskSpec(
            name="image-feature-extraction",
            input_kind=IMAGE,
            description="Turn an image into an embedding vector.",
            run=_image_feature_extraction,
            params=(_POOLING,),
            data_type="Image",
        ),
        TaskSpec(
            name="sentence-similarity",
            input_kind=TEXT,
            description=(
                "Score how similar each of your sentences is to the input text "
                "(cosine similarity of the embeddings, -1 to 1)."
            ),
            # served by the sentence-transformers backend (hfloader.backends)
            run=None,
            params=(
                Param(
                    name="sentences",
                    kind="str",
                    default=None,
                    description=(
                        "Sentences to compare with the input text, "
                        "one per line."
                    ),
                    required=True,
                ),
            ),
            data_type="Text",
        ),
        TaskSpec(
            name="table-question-answering",
            input_kind=TEXT,
            description=(
                "Answer a question (the input text) about a table, given "
                "as CSV."
            ),
            run=_table_question_answering,
            params=(
                Param(
                    name="table",
                    kind="str",
                    default=None,
                    description=(
                        "The table as CSV: a line of column names, then one "
                        "line per row, e.g. 'City,Population' then "
                        "'Lisbon,545000'."
                    ),
                    required=True,
                ),
            ),
            data_type="Text",
        ),
        TaskSpec(
            name="document-question-answering",
            input_kind=IMAGE,
            description=(
                "Answer a question about a document image (a scan, an "
                "invoice, a form)."
            ),
            run=_document_question_answering,
            params=(
                Param(
                    name="question",
                    kind="str",
                    default=None,
                    description="The question, e.g. 'What is the total?'",
                    required=True,
                ),
                Param(
                    name="top_k",
                    kind="int",
                    default=1,
                    description="How many answers to return.",
                    minimum=1,
                ),
            ),
            data_type="Image",
        ),
        TaskSpec(
            name="image-text-to-text",
            input_kind=IMAGE,
            description=(
                "Answer a prompt about an image (describe it, read it, "
                "answer a question) with a vision-language model."
            ),
            run=_image_text_to_text,
            params=(
                Param(
                    name="prompt",
                    kind="str",
                    default="Describe this image.",
                    description="What to ask about the image.",
                ),
                Param(
                    name="max_new_tokens",
                    kind="int",
                    default=128,
                    description="Longest answer, in tokens.",
                    minimum=1,
                    maximum=1024,
                ),
            ),
            data_type="Image",
        ),
        TaskSpec(
            name="mask-generation",
            input_kind=IMAGE,
            description=(
                "Find every object in an image without labels (Segment "
                "Anything). Masks are returned as base64 encoded PNGs."
            ),
            run=_mask_generation,
            params=(
                Param(
                    name="points_per_batch",
                    kind="int",
                    default=64,
                    description=(
                        "Points processed at once; lower it if memory "
                        "runs out."
                    ),
                    minimum=1,
                ),
                Param(
                    name="pred_iou_thresh",
                    kind="float",
                    default=0.88,
                    description="Lowest predicted quality a mask must have.",
                    minimum=0.0,
                    maximum=1.0,
                ),
                Param(
                    name="top_k",
                    kind="int",
                    default=20,
                    description="Return only the best masks (0: all).",
                    minimum=0,
                ),
            ),
            data_type="Image",
        ),
        TaskSpec(
            name="text-to-audio",
            input_kind=TEXT,
            description=(
                "Turn a text into speech or music. The audio is returned "
                "as a base64 encoded WAV file."
            ),
            run=_text_to_audio,
            data_type="Audio",
        ),
        TaskSpec(
            name="video-classification",
            input_kind=VIDEO,
            description="Assign labels to a video.",
            run=_video_classification,
            params=(_TOP_K,),
            data_type="Video",
        ),
    )
}

SUPPORTED_TASKS = tuple(TASKS)


def task_options(task, options):
    """Keep the user `options` that the task declares and that are set.

    Options that the task does not declare are ignored, options that are
    missing, None or empty fall back to the default of the adapter.
    """
    return {
        param.name: options[param.name]
        for param in TASKS[task].params
        if options.get(param.name) not in (None, "")
    }


def run_task(task, pipe, data, options):
    """Run the transformers pipeline `pipe` on `data` with the task's options."""
    spec = TASKS[task]
    if spec.run is None:
        raise ValueError(
            f"Task '{task}' has no transformers pipeline; it is served by "
            "another backend (see hfloader.backends)."
        )
    return to_jsonable(spec.run(pipe, data, **task_options(task, options)))
