"""Which models the libraries installed here can run.

A model can pass every rule of hub.check_eligibility() and still fail to
load: its architecture may be newer than the transformers (or timm) in
the Docker image, or removed from it (TAPEX in transformers 5). This
module asks the installed libraries which architectures they know, so
such models are refused with a clear reason, before deployment.

The same list is published next to the catalogue
(models/supported_model_types.json, see write_supported_table), so the
platform API, which has no transformers installed, can check custom models
too. requirements.txt pins transformers, so the list made by the weekly
workflow matches the Docker image.

When a library is not installed (e.g. the offline tests), nothing is known
and the check is skipped: unsupported_reason() returns None.
"""

import functools
import json
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Libraries whose models are transformers models underneath
_TRANSFORMERS_BASED = ("transformers", "sentence-transformers")


@functools.lru_cache(maxsize=1)
def transformers_model_types():
    """The model types (config.json "model_type") transformers knows.

    Returns (version, frozenset of names), or (None, None) without
    transformers.
    """
    try:
        import transformers
        from transformers.models.auto.configuration_auto import (
            CONFIG_MAPPING_NAMES,
        )
    except ImportError:
        return None, None
    return transformers.__version__, frozenset(CONFIG_MAPPING_NAMES)


@functools.lru_cache(maxsize=1)
def timm_architectures():
    """The architectures timm can build. (None, None) without timm."""
    try:
        import timm
    except ImportError:
        return None, None
    return timm.__version__, frozenset(timm.list_models())


def timm_architecture(spec):
    """The timm architecture of a model: from its config.json, else from
    the name of the timm organisation's repositories ("timm/resnet50.a1_in1k"
    is a resnet50)."""
    if spec.architecture:
        return spec.architecture
    owner, _, name = spec.model_id.partition("/")
    if owner == "timm" and name:
        return name.split(".", 1)[0]
    return None


def unsupported_reason(spec, table=None):
    """Why the libraries here cannot run the model of `spec`, or None.

    `table` is a published list (see supported_table()); without it, the
    installed libraries are asked. None also means "cannot tell".
    """
    if spec.library in _TRANSFORMERS_BASED:
        if not spec.model_type:
            return None
        if table is not None:
            version, known = table.get("transformers"), table.get("model_types")
        else:
            version, known = transformers_model_types()
        if known is not None and spec.model_type not in known:
            return (
                f"model type '{spec.model_type}' is not supported by "
                f"transformers {version} in the loader image"
            )
    elif spec.library == "timm":
        architecture = timm_architecture(spec)
        if not architecture:
            return None
        if table is not None:
            version = table.get("timm")
            known = table.get("timm_architectures")
        else:
            version, known = timm_architectures()
        if known is not None and architecture not in known:
            return (
                f"timm architecture '{architecture}' is not supported by "
                f"timm {version} in the loader image"
            )
    return None


def supported_table():
    """What the installed libraries can run, for the platform API."""
    transformers_version, model_types = transformers_model_types()
    timm_version, architectures = timm_architectures()
    return {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "transformers": transformers_version,
        "model_types": sorted(model_types) if model_types else None,
        "timm": timm_version,
        "timm_architectures": (
            sorted(architectures) if architectures else None
        ),
    }


def write_supported_table(path):
    """Write supported_table() to `path` (JSON). Refuses an empty table."""
    table = supported_table()
    if not table["model_types"]:
        raise RuntimeError(
            "transformers is not installed, so the supported model types "
            "are unknown; install the versions of requirements.txt"
        )
    with open(path, "w", encoding="utf-8") as file:
        json.dump(table, file, indent=1)
        file.write("\n")
    logger.info(
        "Wrote %d model types (transformers %s) and %s timm architectures "
        "to %s",
        len(table["model_types"]),
        table["transformers"],
        len(table["timm_architectures"] or ()),
        path,
    )
    return table
