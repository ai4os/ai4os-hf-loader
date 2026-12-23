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


def _property(name, value):
    return {"@type": "PropertyValue", "name": name, "value": value}


def _evaluations(results):
    """fair4ml:MLModelEvaluation records from the card's model-index."""
    return [
        {
            "@type": "fair4ml:MLModelEvaluation",
            "evaluationDataset": {
                "@type": "Dataset",
                "name": " / ".join(
                    str(part)
                    for part in (result["dataset"], result.get("dataset_config"))
                    if part
                ),
                **(
                    {"url": f"{HUB_URL}/datasets/{result['dataset_id']}"}
                    if result.get("dataset_id")
                    and "/" in str(result["dataset_id"])
                    else {}
                ),
            },
            "evaluationMetrics": [
                _property(metric["name"], metric["value"])
                for metric in result["metrics"]
            ],
            # the task is the model's mlTask; keep which split was used
            **(
                {"description": f"split: {result['split']}"}
                if result.get("split")
                else {}
            ),
        }
        for result in results
    ]


# What already has its own property: the architecture's class names and
# family go in fair4ml:modelCategory, not again in the hyperparameters
_NOT_HYPERPARAMETERS = {"architectures", "architecture", "model_type"}


def _hyperparameters(architecture):
    return {
        key: value
        for key, value in (architecture or {}).items()
        if key not in _NOT_HYPERPARAMETERS
    }


def _repo_properties(repo):
    """The properties that come from the model card and config."""
    if not repo:
        return {}
    hardware = repo.get("hardware") or {}
    software = repo.get("dependencies") or {}
    # the library itself is runtimePlatform
    requirements = [
        package
        for package in software.get("packages") or []
        if package != software.get("library")
    ]
    requirements += [
        f"{name} (saved with {version})"
        for name, version in (software.get("saved_with") or {}).items()
    ]
    architecture = repo.get("architecture") or {}
    category = architecture.get("architectures") or architecture.get(
        "architecture"
    )
    citations = list(repo.get("papers") or [])
    if repo.get("citation"):
        citations.append(repo["citation"])
    return {
        "description": repo.get("description"),
        "author": repo.get("authors") or None,
        "fair4ml:intendedUse": repo.get("intended_use"),
        "fair4ml:modelRisksBiasLimitations": repo.get("limitations"),
        "fair4ml:modelCategory": category or architecture.get("model_type"),
        "fair4ml:hasEvaluation": _evaluations(repo.get("evaluation") or []),
        "citation": citations or None,
        "softwareRequirements": requirements or None,
        "memoryRequirements": (
            f"about {hardware['estimated_memory_gb']} GB"
            if hardware.get("estimated_memory_gb")
            else None
        ),
        "processorRequirements": (
            "GPU recommended" if hardware.get("gpu_recommended") else "CPU"
        ),
    }


def fair4ml_record(spec, eligible=True, reasons=(), repo=None):
    """Return a JSON-LD record for the model of `spec` (a hub.ModelSpec).

    `repo` is what hfloader.model_card.summarize() read from the model
    card and config; without it, the record has the Hub's facts only.
    """
    tags = list(spec.tags)
    base_models = [
        m for m in _tag_values(tags, "base_model")
        # skip the Hub's "base_model:finetune:<id>", "...:quantized:<id>"
        if ":" not in m
    ]
    datasets = _tag_values(tags, "dataset")
    page = f"{HUB_URL}/{spec.model_id}"
    revision = spec.sha or "main"

    record = {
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
        "fair4ml:sharedBy": (
            {"name": spec.author, "url": f"{HUB_URL}/{spec.author}"}
            if spec.author
            else None
        ),
        "fair4ml:fineTunedFrom": [f"{HUB_URL}/{m}" for m in base_models],
        "fair4ml:trainedOn": [f"{HUB_URL}/datasets/{d}" for d in datasets],
        # tags not already in their own property (library, task, licence,
        # datasets, base model and papers are)
        "keywords": [
            tag
            for tag in tags
            if ":" not in tag and tag not in (spec.library, spec.task)
        ],
        "runtimePlatform": spec.library,
        "contentSize": spec.size_bytes,
        "dateModified": spec.last_modified,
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
            # FAIR4ML 0.1.0 has no hyperparameter property (to agree with
            # T11.1); until then they are kept here
            _property(
                "architectureHyperparameters",
                _hyperparameters((repo or {}).get("architecture")),
            ),
            _property(
                "trainingHyperparameters",
                (repo or {}).get("training_hyperparameters") or {},
            ),
            _property("numberOfParameters", spec.parameters),
        ],
        **_repo_properties(repo),
    }
    record["additionalProperty"] = [
        prop for prop in record["additionalProperty"] if prop["value"] is not None
    ]
    # leave out what is unknown, not only empty
    return {
        key: value
        for key, value in record.items()
        if value is not None and value != [] and value != {}
    }
