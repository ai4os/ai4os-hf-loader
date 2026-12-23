"""Generic loader that serves a Hugging Face model on the AI4EOSC platform.

One container image serves any eligible model of the Hugging Face Hub. The
model is chosen when the container starts, through the ``MODEL_NAME``
environment variable, exactly like the ai4life loader does for the
BioImage Model Zoo. How it is loaded and run depends on its library
(``transformers``, ``timm`` or ``sentence-transformers``); see
``hfloader.backends``.

Public functions used by the API (``api/__init__.py``):

* :func:`warm` downloads and loads the model,
* :func:`predict` runs it on one input,
* :func:`describe` returns the model metadata, including a FAIR4ML
  record for the FLUID-AI model registry.
"""

import logging
import threading

from hfloader import backends, config, hub, metadata, model_card, tasks

logger = logging.getLogger(__name__)
logger.setLevel(config.LOG_LEVEL)

_LOCK = threading.Lock()
_PIPELINE = None


def _device():
    """Return the device to run on ("cpu", "cuda:0", ...)."""
    if config.DEVICE != "auto":
        return config.DEVICE
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _build_pipeline(spec):
    """Download (if needed) and load the model of `spec`.

    The backend of the model's library does the work: a transformers
    pipeline, a timm model or a SentenceTransformer (hfloader.backends).
    """
    backend = backends.for_spec(spec)
    device = _device()
    logger.info(
        "Loading '%s' (%s, task %s, revision %s) on %s",
        spec.model_id,
        backend.library,
        spec.task,
        spec.sha or config.MODEL_REVISION or "main",
        device,
    )
    return backend.load(spec, device)


def get_pipeline():
    """Return the loaded pipeline, loading it on first use."""
    global _PIPELINE  # pylint: disable=global-statement
    if _PIPELINE is None:
        with _LOCK:
            if _PIPELINE is None:
                spec = hub.get_model_spec()
                hub.verify_model(spec)
                _PIPELINE = _build_pipeline(spec)
    return _PIPELINE


def warm(**kwargs):  # pylint: disable=unused-argument
    """Main/public method to start up the model."""
    get_pipeline()


def _file_path(upload):
    """Return the path of a file uploaded through DEEPaaS (or a path)."""
    return getattr(upload, "filename", upload)


def _load_image(upload):
    """Open an uploaded image as RGB, applying its EXIF orientation."""
    from PIL import Image, ImageOps

    with Image.open(_file_path(upload)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _load_audio(upload):
    """Read an uploaded audio file. The pipeline decodes it with ffmpeg."""
    with open(_file_path(upload), "rb") as file:
        return file.read()


def _load_input(spec, options):
    """Pick and load the input of the task from the request options."""
    kind = tasks.TASKS[spec.task].input_kind
    if kind == tasks.TEXT:
        text = options.get("text")
        if not text or not text.strip():
            raise ValueError("The 'text' input is empty.")
        return text
    upload = options.get("input_file")
    if upload is None:
        raise ValueError("The 'input_file' input is missing.")
    if kind == tasks.IMAGE:
        return _load_image(upload)
    if kind == tasks.VIDEO:
        # the pipeline opens the file itself (with PyAV)
        return str(_file_path(upload))
    return _load_audio(upload)


def predict(**options):
    """Main/public method to perform prediction.

    Arguments:
        **options -- The request: `text` or `input_file` plus the options
            of the task (see `hfloader.tasks`).

    Returns:
        A dict with the model reference and the predictions as JSON data.
    """
    spec = hub.get_model_spec()
    pipe = get_pipeline()
    data = _load_input(spec, options)
    backend = backends.for_spec(spec)
    with _LOCK:  # one inference at a time on the shared model
        predictions = backend.run(spec.task, pipe, data, options)
    return {
        "model": spec.model_id,
        "revision": spec.sha,
        "task": spec.task,
        "predictions": predictions,
    }


def describe():
    """Return the metadata of the configured model and how to call it."""
    spec = hub.get_model_spec()
    task = tasks.TASKS[spec.task]
    info = spec.to_dict()
    info["task_description"] = task.description
    info["input"] = "text" if task.input_kind == tasks.TEXT else "input_file"
    info["input_kind"] = task.input_kind
    info["options"] = {
        param.name: {
            "type": param.kind,
            "default": param.default,
            "required": param.required,
            "description": param.description,
            "choices": list(param.choices) if param.choices else None,
            "minimum": param.minimum,
            "maximum": param.maximum,
        }
        for param in task.params
    }
    info["not_eligible_because"] = hub.check_eligibility(
        spec, allow_gated=bool(config.HF_TOKEN)
    )
    # What the model card and config.json say (best effort, cached)
    info["model_card"] = model_card.describe_repo(spec)
    # Description for the FLUID-AI model registry (FAIR4ML / schema.org)
    info["fair4ml"] = metadata.fair4ml_record(
        spec,
        eligible=not info["not_eligible_because"],
        reasons=info["not_eligible_because"],
        repo=info["model_card"],
    )
    if task.name == "fill-mask" and _PIPELINE is not None:
        tokenizer = getattr(_PIPELINE, "tokenizer", None)
        info["mask_token"] = getattr(tokenizer, "mask_token", None)
    return info
