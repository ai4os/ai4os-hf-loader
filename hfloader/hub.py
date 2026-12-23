"""Discovery side of the loader: model metadata and eligibility rules.

The BioImage Model Zoo has one specification that every model follows, so
the ai4life loader only had to check the format version and the weights.
The Hugging Face Hub has no such guarantee. This module therefore decides,
from the metadata of a repository alone, whether the loader can serve a
model safely:

* the model is made with an allowed library that has a backend
  (``transformers``, ``timm``, ``sentence-transformers``; see
  ``hfloader.backends``),
* its task is one of ``hfloader.tasks.TASKS`` and that backend serves it,
* the repository is public, not disabled and (by default) not gated,
* it needs no code from the repository (``trust_remote_code`` stays off),
* it ships ``safetensors`` weights (no pickle files),
* its licence is on the allow-list,
* its weights are below the size limit, and
* the Hub's security scans found no issue in its files.

The same rules are used by ``filter_models.py`` to build the catalogue for
the dashboard and by ``hfloader.warm`` before a model is loaded.
"""

import dataclasses
import functools
import json
import logging
import re
from dataclasses import dataclass
from typing import Optional, Tuple

from hfloader import backends, compat, config, tasks

logger = logging.getLogger(__name__)
logger.setLevel(config.LOG_LEVEL)

HUB_URL = "https://huggingface.co"

# Weights `transformers` downloads: model.safetensors, or the shards
# model-00001-of-00003.safetensors. Other copies in a repository (onnx/,
# tf_model.h5, ...) are not downloaded and must not count for the size.
_WEIGHTS_RE = re.compile(r"^model(-\d+-of-\d+)?\.safetensors$")


@dataclass(frozen=True)
class ModelSpec:
    """What the loader needs to know about a model repository."""

    model_id: str
    task: Optional[str] = None
    sha: Optional[str] = None  # commit the metadata was read from
    library: Optional[str] = None
    license: Optional[str] = None
    gated: bool = False
    private: bool = False
    disabled: bool = False
    custom_code: bool = False
    has_safetensors: bool = False
    size_bytes: Optional[int] = None
    downloads: Optional[int] = None
    likes: Optional[int] = None
    last_modified: Optional[str] = None
    tags: Tuple[str, ...] = ()
    # The architecture family from the model's config.json (e.g. "bert")
    model_type: Optional[str] = None
    # A timm model's architecture, from its config.json (e.g. "resnet50")
    architecture: Optional[str] = None
    # The user or organisation that shares the repository
    author: Optional[str] = None
    # Number of parameters, as the Hub counts them in the safetensors files
    parameters: Optional[int] = None
    # Files the Hub's malware/pickle scanners flagged (empty if none, or if
    # the scan status was not requested)
    files_with_issues: Tuple[str, ...] = ()
    # False if the Hub could not be reached and nothing is known for sure
    verified: bool = True

    @property
    def url(self):
        """Web page of the model on the Hub."""
        return f"{HUB_URL}/{self.model_id}"

    def to_dict(self):
        """Return the spec as JSON data (for the catalogue and metadata)."""
        data = dataclasses.asdict(self)
        data["tags"] = list(self.tags)
        data["files_with_issues"] = list(self.files_with_issues)
        data["source"] = self.url
        return data

    @classmethod
    def from_dict(cls, data):
        """Build a spec from a catalogue entry, ignoring unknown keys."""
        names = {field.name for field in dataclasses.fields(cls)}
        known = {key: value for key, value in data.items() if key in names}
        known["tags"] = tuple(known.get("tags") or ())
        known["files_with_issues"] = tuple(
            known.get("files_with_issues") or ()
        )
        return cls(**known)


def _license_of(info, tags):
    """Return the licence identifier of a repository, or None."""
    for tag in tags:
        if tag.startswith("license:"):
            return tag.split(":", 1)[1].lower()
    card = getattr(info, "card_data", None)
    value = None
    if isinstance(card, dict):
        value = card.get("license")
    elif card is not None:
        value = getattr(card, "license", None)
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return str(value).lower() if value else None


# Scan results that make a model ineligible. The Hub also reports other
# levels, e.g. "error" when a scanner could not process a file (it lists
# README.md of google/vit-base-patch16-224 that way); those are not findings.
_BLOCKING_SCAN_LEVELS = frozenset({"unsafe", "caution"})
# Files that are never loaded or executed: a scan finding there is no risk.
_NOT_LOADED = (".md", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")
# Training leftovers that some repositories keep (the Trainer's arguments,
# optimizer, scheduler and random-number states, and whole intermediate
# checkpoints). The loader never downloads or opens them: it loads only the
# model's safetensors weights and its config and tokenizer files. The
# scanners flag them because they are pickle files.
_TRAINING_STATE = re.compile(
    r"(^|/)("
    r"training_args\.bin"
    r"|trainer_state\.json"
    r"|(optimizer|scheduler|scaler)\.(pt|bin)"
    r"|rng_state(_\d+)?\.pth"
    r"|training_state\.(pt|pth|bin)"
    r")$"
    r"|(^|/)checkpoint-\d+/",
    re.IGNORECASE,
)


def is_training_state(name):
    """True for a training leftover the loader never downloads or opens."""
    return bool(_TRAINING_STATE.search(name))


def _files_with_issues(info):
    """Return the loadable files the Hub's security scans found unsafe.

    Entries without a level are counted as findings, to stay on the safe
    side if the Hub changes its format.
    """
    status = getattr(info, "security_repo_status", None) or {}
    if not isinstance(status, dict):
        status = getattr(status, "__dict__", {}) or {}
    files = (
        status.get("filesWithIssues") or status.get("files_with_issues") or ()
    )
    names = []
    for item in files:
        level = None
        if isinstance(item, dict):
            level = item.get("level")
            item = item.get("path") or item.get("rfilename") or str(item)
        name = str(item)
        if name.lower().endswith(_NOT_LOADED) or is_training_state(name):
            continue
        blocking = str(level).lower() in _BLOCKING_SCAN_LEVELS
        if level is not None and not blocking:
            logger.debug("Scan level '%s' for %s ignored", level, name)
            continue
        names.append(name)
    return tuple(names)


def spec_from_info(info):
    """Build a :class:`ModelSpec` from a ``huggingface_hub.ModelInfo``.

    Only attributes are read, so any object with the same attributes
    works (the tests use ``types.SimpleNamespace``).
    """
    tags = tuple(getattr(info, "tags", None) or ())
    repo_config = getattr(info, "config", None) or {}
    siblings = getattr(info, "siblings", None) or ()

    weights = [
        sibling
        for sibling in siblings
        if _WEIGHTS_RE.match(getattr(sibling, "rfilename", "") or "")
    ]
    sizes = [getattr(sibling, "size", None) for sibling in weights]
    known_size = bool(sizes) and all(size is not None for size in sizes)

    last_modified = getattr(info, "last_modified", None)
    if last_modified is not None and not isinstance(last_modified, str):
        last_modified = last_modified.isoformat()

    return ModelSpec(
        model_id=getattr(info, "id", None) or getattr(info, "modelId"),
        task=tasks.canonical_task(getattr(info, "pipeline_tag", None)),
        sha=getattr(info, "sha", None),
        library=getattr(info, "library_name", None),
        license=_license_of(info, tags),
        # `gated` is False, "auto" or "manual"
        gated=bool(getattr(info, "gated", False)),
        private=bool(getattr(info, "private", False)),
        disabled=bool(getattr(info, "disabled", False)),
        custom_code="custom_code" in tags or "auto_map" in repo_config,
        has_safetensors=bool(weights),
        size_bytes=sum(sizes) if known_size else None,
        downloads=getattr(info, "downloads", None),
        likes=getattr(info, "likes", None),
        last_modified=last_modified,
        tags=tags,
        model_type=repo_config.get("model_type"),
        architecture=repo_config.get("architecture"),
        author=getattr(info, "author", None),
        parameters=getattr(getattr(info, "safetensors", None), "total", None),
        files_with_issues=_files_with_issues(info),
    )


def check_eligibility(
    spec,
    allowed_licenses=None,
    max_size_gb=None,
    allow_gated=False,
    allowed_libraries=None,
):
    """Return the reasons why the loader must not serve a model.

    An empty list means the model is eligible.
    """
    if allowed_libraries is None:
        allowed_libraries = config.ALLOWED_LIBRARIES
    if allowed_licenses is None:
        allowed_licenses = config.ALLOWED_LICENSES
    if max_size_gb is None:
        max_size_gb = config.MAX_MODEL_SIZE_GB

    if not spec.verified:
        return [
            "the model metadata could not be read from the Hub, "
            "so the eligibility rules cannot be checked"
        ]

    reasons = []
    backend = backends.BACKENDS.get(spec.library)
    if spec.task not in tasks.TASKS:
        reasons.append(f"task '{spec.task}' is not supported")
    elif backend is not None and spec.task not in backend.tasks:
        reasons.append(
            f"task '{spec.task}' is not supported for "
            f"'{spec.library}' models"
        )
    if spec.library not in allowed_libraries or backend is None:
        reasons.append(f"library '{spec.library}' is not allowed")
    if (
        spec.task == "table-question-answering"
        and spec.library == "transformers"
        and spec.model_type not in (None, "tapas")
    ):
        # transformers 5 removed TAPEX; its pipeline runs TAPAS models only
        reasons.append(
            f"only TAPAS models can answer questions on tables "
            f"(this is a '{spec.model_type}' model)"
        )
    # The libraries of the image must know the architecture: a model can
    # pass every other rule and still be newer than the image's
    # transformers (hfloader.compat)
    unsupported = compat.unsupported_reason(spec)
    if unsupported:
        reasons.append(unsupported)
    if spec.private:
        reasons.append("the repository is private")
    if spec.disabled:
        reasons.append("the repository is disabled")
    if spec.gated and not allow_gated:
        reasons.append("the model is gated (set HF_TOKEN to use it)")
    if spec.custom_code:
        reasons.append(
            "the model needs code from its repository "
            "(trust_remote_code), which the loader never runs"
        )
    if not spec.has_safetensors:
        reasons.append("the repository has no safetensors weights")
    if "*" not in allowed_licenses:
        if spec.license is None:
            reasons.append("the model declares no licence")
        elif spec.license not in allowed_licenses:
            reasons.append(f"licence '{spec.license}' is not allowed")
    if spec.files_with_issues:
        reasons.append(
            "the Hub's security scan flagged "
            + ", ".join(spec.files_with_issues)
        )
    if spec.size_bytes is not None:
        size_gb = spec.size_bytes / 1024**3
        if size_gb > max_size_gb:
            reasons.append(
                f"the weights are {size_gb:.1f} GB, "
                f"the limit is {max_size_gb:g} GB"
            )
    return reasons


def model_info_with_scans(api, model_id, revision=None):
    """Read a repository's metadata with file sizes and security scan status.

    Older huggingface_hub versions have no `securityStatus` argument; the
    metadata is then read without it (and no scan result is known).
    """
    try:
        return api.model_info(
            model_id,
            revision=revision,
            files_metadata=True,
            securityStatus=True,
        )
    except TypeError:
        return api.model_info(
            model_id, revision=revision, files_metadata=True
        )


def fetch_model_info(model_id, revision=None, token=None):
    """Read the metadata of one repository from the Hub (with file sizes)."""
    from huggingface_hub import HfApi

    return model_info_with_scans(HfApi(token=token), model_id, revision)


def read_filtered_models(path=None):
    """Return the catalogue written by ``filter_models.py`` ({} if none)."""
    path = path or config.FILTERED_MODELS_FILE
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError) as err:
        logger.debug("No model catalogue at %s: %s", path, err)
        return {}


def _offline_spec(model_id):
    """Best spec available without the Hub, or None.

    Uses the catalogue entry if the model is in it (it was checked when
    the catalogue was built). Otherwise only the task from ``HF_TASK`` is
    known and the spec is marked as not verified.
    """
    entry = read_filtered_models().get(model_id)
    if entry:
        return ModelSpec.from_dict(entry)
    if config.TASK_OVERRIDE:
        return ModelSpec(
            model_id=model_id,
            task=tasks.canonical_task(config.TASK_OVERRIDE),
            verified=False,
        )
    return None


@functools.lru_cache(maxsize=None)
def get_model_spec():
    """Return the spec of the configured model (``MODEL_NAME``).

    The result is cached: the model of a deployment never changes.

    Raises:
        RuntimeError: the model cannot be found, or its task is unknown
            or not supported, so no API can be built for it.
    """
    model_id = config.MODEL_NAME
    try:
        info = fetch_model_info(
            model_id, config.MODEL_REVISION, config.HF_TOKEN
        )
        spec = spec_from_info(info)
    except Exception as err:  # network down, wrong name, gated, ...
        spec = _offline_spec(model_id)
        if spec is None:
            raise RuntimeError(
                f"Cannot read model '{model_id}' from the Hugging Face "
                f"Hub: {err}"
            ) from err
        logger.warning(
            "Hub not reachable for '%s' (%s); using local information.",
            model_id,
            err,
        )

    if config.TASK_OVERRIDE:
        spec = dataclasses.replace(
            spec, task=tasks.canonical_task(config.TASK_OVERRIDE)
        )
    if spec.task is None:
        raise RuntimeError(
            f"Model '{model_id}' declares no task (pipeline_tag). "
            "Set HF_TASK to one of: " + ", ".join(tasks.SUPPORTED_TASKS)
        )
    if spec.task not in tasks.TASKS:
        raise RuntimeError(
            f"Task '{spec.task}' of model '{model_id}' is not supported. "
            "Supported tasks: " + ", ".join(tasks.SUPPORTED_TASKS)
        )
    return spec


def verify_model(spec):
    """Raise if the configured model breaks the eligibility rules.

    A gated model is accepted when a token is configured. Nothing is
    raised when ``HFLOADER_ENFORCE_ELIGIBILITY`` is off, but the reasons
    are still logged.
    """
    reasons = check_eligibility(spec, allow_gated=bool(config.HF_TOKEN))
    if not reasons:
        return
    message = f"Model '{spec.model_id}' is not eligible: " + "; ".join(reasons)
    if config.ENFORCE_ELIGIBILITY:
        raise RuntimeError(
            message + ". Set HFLOADER_ENFORCE_ELIGIBILITY=false to load "
            "it anyway."
        )
    logger.warning("%s. Loading it anyway (enforcement is off).", message)
