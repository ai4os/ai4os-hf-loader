"""Describe a model as a FAIR4ML / schema.org JSON-LD record.

This is the record for the FLUID-AI model registry (T11.3): which model,
at which exact commit, under which licence, for which task, derived from
which base model and datasets, and why the loader accepted it.

The mapping is a first draft to agree with T11.1 (MLDCAT-AP, FAIR4ML).
Properties use FAIR4ML 0.1.0 where one exists, otherwise schema.org.
"""

from datetime import datetime, timezone

HUB_URL = "https://huggingface.co"


def _tag_values(tags, prefix):
    """Values of the Hub tags "prefix:value" (base_model:..., dataset:...)."""
    start = prefix + ":"
    return [tag[len(start):] for tag in tags if tag.startswith(start)]


def fair4ml_record(spec, eligible=True, reasons=()):
    """Return a JSON-LD record for the model of `spec` (a hub.ModelSpec)."""
    tags = list(spec.tags)
    base_models = [
        m for m in _tag_values(tags, "base_model")
        # skip the Hub's "base_model:finetune:<id>", "...:quantized:<id>"
        if ":" not in m
    ]
    datasets = _tag_values(tags, "dataset")
    page = f"{HUB_URL}/{spec.model_id}"
    revision = spec.sha or "main"

    return {
        "@context": {
            "@vocab": "https://schema.org/",
            "fair4ml": "https://w3id.org/fair4ml#",
        },
        "@type": "fair4ml:MLModel",
        "@id": f"{page}/tree/{revision}",
        "identifier": f"hf:{spec.model_id}@{revision}",
        "name": spec.model_id,
        "url": page,
        # the commit SHA pins the exact files
        "version": spec.sha,
        "license": (
            f"https://spdx.org/licenses/{spec.license}"
            if spec.license
            else None
        ),
        "fair4ml:mlTask": spec.task,
        "fair4ml:fineTunedFrom": [f"{HUB_URL}/{m}" for m in base_models],
        "fair4ml:trainedOn": [f"{HUB_URL}/datasets/{d}" for d in datasets],
        "keywords": [tag for tag in tags if ":" not in tag],
        "runtimePlatform": spec.library,
        "contentSize": spec.size_bytes,
        "dateModified": spec.last_modified,
        "isBasedOn": page,
        "sdDatePublished": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        # FLUID-AI specific: the result of the eligibility rules
        "additionalProperty": [
            {"@type": "PropertyValue", "name": "eligible", "value": eligible},
            {
                "@type": "PropertyValue",
                "name": "notEligibleBecause",
                "value": list(reasons),
            },
            {
                "@type": "PropertyValue",
                "name": "securityScanIssues",
                "value": list(spec.files_with_issues),
            },
        ],
    }
