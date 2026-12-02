"""Module to define CONSTANTS used across the AI-model package.

Everything here is read from environment variables, so a deployment is
configured the same way as the ai4life loader: the platform sets
``MODEL_NAME`` (and optionally the other variables) when it starts the
container.

By convention, the CONSTANTS defined in this module are in UPPER_CASE.
"""

# Do NOT import anything from `api` or `hfloader` packages here.
# That might create circular dependencies.
import logging
import os
from pathlib import Path


def _env_bool(name, default):
    """Read a boolean environment variable (1/true/yes/on, any case)."""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_list(name, default):
    """Read a comma separated environment variable as a frozenset."""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return frozenset(default)
    return frozenset(v.strip().lower() for v in value.split(",") if v.strip())


BASE_PATH = Path(__file__).resolve(strict=True).parents[1]

# Path definition for the catalogue of eligible models
MODELS_PATH = Path(os.getenv("HFLOADER_MODELS_PATH", BASE_PATH / "models"))
# Path definition for data folder
DATA_PATH = Path(os.getenv("HFLOADER_DATA_PATH", BASE_PATH / "data"))
# Catalogue written by `python -m hfloader.filter_models`
FILTERED_MODELS_FILE = MODELS_PATH / "filtered_models.json"

# logging level across various modules can be setup via HFLOADER_LOG_LEVEL,
# options: DEBUG, INFO(default), WARNING, ERROR, CRITICAL
ENV_LOG_LEVEL = os.getenv("HFLOADER_LOG_LEVEL", "INFO")
LOG_LEVEL = getattr(logging, ENV_LOG_LEVEL.upper())

# --- Which model to serve -------------------------------------------------
# Hugging Face repository id, e.g. "google/vit-base-patch16-224".
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    default="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)
# Branch, tag or commit to serve. The commit it resolves to is pinned and
# reported in the metadata and in every prediction.
MODEL_REVISION = os.getenv("MODEL_REVISION") or None
# Force a task instead of the model's `pipeline_tag` (for models that have
# no tag, or that can serve several tasks).
TASK_OVERRIDE = os.getenv("HF_TASK") or None
# Access token, only needed for gated models.
HF_TOKEN = os.getenv("HF_TOKEN") or None

# --- Eligibility rules ----------------------------------------------------
# Refuse to load a model that breaks the rules below. Disable only for
# offline deployments or for models you have reviewed yourself.
ENFORCE_ELIGIBILITY = _env_bool("HFLOADER_ENFORCE_ELIGIBILITY", True)
# Libraries (the Hub `library_name`) a model may be made with. Many image
# models of the Hub are "timm" models; recent transformers versions can
# load them too, but that is not tested here, so it is opt-in:
# HFLOADER_ALLOWED_LIBRARIES="transformers,timm"
ALLOWED_LIBRARIES = _env_list(
    "HFLOADER_ALLOWED_LIBRARIES", default=("transformers",)
)
# Licences (Hub identifiers) a model may have. "*" accepts any licence.
ALLOWED_LICENSES = _env_list(
    "HFLOADER_ALLOWED_LICENSES",
    default=(
        "apache-2.0",
        "mit",
        "bsd",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause-clear",
        "cc0-1.0",
        "cc-by-4.0",
        "isc",
        "mpl-2.0",
        "unlicense",
    ),
)
# Largest weights (in GB) the loader accepts.
MAX_MODEL_SIZE_GB = float(os.getenv("HFLOADER_MAX_MODEL_SIZE_GB", "5"))

# --- Runtime --------------------------------------------------------------
# "auto" (GPU if there is one), "cpu", "cuda", "cuda:1", ...
DEVICE = os.getenv("HFLOADER_DEVICE", "auto")
