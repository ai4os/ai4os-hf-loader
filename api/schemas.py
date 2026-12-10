"""Module for defining custom web fields to use on the API interface.
This module is used by the API server to generate the input form for the
prediction method.

Unlike a module that serves one model, the form here depends on the task
of the model chosen at deployment (``MODEL_NAME``): an image model gets a
file upload, a text model a text box, and each task its own options. The
schema is therefore built from ``hfloader.tasks`` the first time it is
needed, not at import time, so importing this module never needs the
network.
"""

import functools

import marshmallow
from webargs import fields, validate

import hfloader as aimodel

from . import responses

_FIELD_TYPES = {
    "int": fields.Integer,
    "float": fields.Float,
    "str": fields.String,
    "bool": fields.Boolean,
}

_FILE_HELP = {
    aimodel.tasks.IMAGE: "Image file (png, jpg, tiff, bmp...).",
    aimodel.tasks.AUDIO: "Audio file (wav, flac, mp3, ogg...).",
    aimodel.tasks.VIDEO: "Video file (mp4, avi, mov, webm...).",
}


def field_for(param):
    """Turn a `hfloader.tasks.Param` into a web field."""
    validators = []
    if param.choices:
        validators.append(validate.OneOf(list(param.choices)))
    if param.minimum is not None or param.maximum is not None:
        validators.append(
            validate.Range(min=param.minimum, max=param.maximum)
        )
    kwargs = {
        "metadata": {"description": param.description},
        "validate": validators,
    }
    if param.required:
        kwargs["required"] = True
    else:
        kwargs["load_default"] = param.default
    return _FIELD_TYPES[param.kind](**kwargs)


def build_pred_args_schema(spec):
    """Build the prediction arguments schema for the model of `spec`."""
    task = aimodel.tasks.TASKS[spec.task]
    attrs = {}

    # Same first field as the ai4life loader: it tells which model the
    # deployment serves. It has a single allowed value.
    attrs["model_name"] = fields.String(
        metadata={
            "description": f"\nThe model '**{spec.model_id}**' "
            f"({spec.task}) has been loaded for inference. "
            "For more information about the model, please check the "
            "**Metadata method**.",
        },
        validate=validate.OneOf([spec.model_id]),
        load_default=spec.model_id,
    )

    if task.input_kind == aimodel.tasks.TEXT:
        attrs["text"] = fields.String(
            metadata={"description": f"Input text. {task.description}"},
            required=True,
        )
    else:
        attrs["input_file"] = fields.Field(
            metadata={
                "description": (
                    f"{_FILE_HELP[task.input_kind]} {task.description}"
                ),
                "type": "file",
                "location": "form",
            },
            required=True,
        )

    for param in task.params:
        attrs[param.name] = field_for(param)

    attrs["accept"] = fields.String(
        metadata={
            "description": "Return format for method response.",
            "location": "headers",
        },
        load_default="application/json",
        validate=validate.OneOf(list(responses.content_types)),
    )
    # Keep the fields in the order above (model, input, options, accept).
    # Without it, marshmallow 3 keeps the field names in a set, whose order
    # changes from one Python process to the next.
    attrs["Meta"] = type("Meta", (), {"ordered": True})
    return type("PredArgsSchema", (marshmallow.Schema,), attrs)


@functools.lru_cache(maxsize=None)
def pred_args_schema():
    """Return the prediction schema of the configured model (cached)."""
    return build_pred_args_schema(aimodel.hub.get_model_spec())
