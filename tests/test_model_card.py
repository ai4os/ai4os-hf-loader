"""Tests for what the loader reads from model cards and config.json."""

import json
import types

import hfloader
from hfloader import hub, metadata, model_card

# A card as the Hugging Face Trainer writes it, with evaluation results
TRAINER_CARD = """---
license: apache-2.0
base_model: distilbert/distilbert-base-uncased
datasets:
- imdb
model-index:
- name: distilbert-imdb
  results:
  - task:
      type: text-classification
      name: Text Classification
    dataset:
      name: imdb
      type: imdb
      split: test
    metrics:
    - type: accuracy
      value: 0.93
      name: Accuracy
    - type: f1
      value: 0.92
---

<!-- This model card has been generated automatically -->

# distilbert-imdb

This model is a fine-tuned version of distilbert-base-uncased on the imdb
dataset. It classifies movie reviews as positive or negative.

## Model description

A small sentiment classifier for English movie reviews.

## Intended uses & limitations

Sentiment of English reviews. Not tested on other domains.

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 2e-05
- train_batch_size: 16
- seed: 42
- optimizer: Adam with betas=(0.9,0.999) and epsilon=1e-08
- num_epochs: 3

### Framework versions

- Transformers 4.44.0
"""

# A card from the Hub's template, with authors, risks and a citation
TEMPLATE_CARD = """---
license: mit
---

# Model Card for Ocean Plankton Classifier

![logo](logo.png)

## Model Details

### Model Description

- **Developed by:** Marine AI Lab, Example University
- **Model type:** Vision Transformer

## Uses

### Direct Use

Classify plankton images from imaging flow cytometers.

### Out-of-Scope Use

[More Information Needed]

## Bias, Risks, and Limitations

Trained on North Atlantic samples only; accuracy drops elsewhere.

## Citation

See https://arxiv.org/abs/2401.01234 and https://doi.org/10.5281/zenodo.123.

```bibtex
@article{plankton2024,
  title={Plankton classification},
  year={2024}
}
```
"""

BERT_CONFIG = {
    "model_type": "distilbert",
    "architectures": ["DistilBertForSequenceClassification"],
    "hidden_size": 768,
    "num_hidden_layers": 6,
    "vocab_size": 30522,
    "id2label": {"0": "NEGATIVE", "1": "POSITIVE"},
    "transformers_version": "4.44.0",
    "unrelated": "not kept",
}


def spec_of(make_info, **overrides):
    return hub.spec_from_info(make_info(**overrides))


def test_trainer_card(make_info):
    spec = spec_of(make_info, tags=["arxiv:1910.01108"])
    repo = model_card.summarize(spec, TRAINER_CARD, BERT_CONFIG)

    assert repo["description"] == (
        "A small sentiment classifier for English movie reviews."
    )
    assert "Not tested on other domains" in repo["intended_use"]
    assert "Not tested on other domains" in repo["limitations"]
    assert repo["training_hyperparameters"] == {
        "learning_rate": "2e-05",
        "train_batch_size": "16",
        "seed": "42",
        "optimizer": "Adam with betas=(0.9,0.999) and epsilon=1e-08",
        "num_epochs": "3",
    }
    assert repo["evaluation"] == [
        {
            "task": "text-classification",
            "dataset": "imdb",
            "dataset_id": "imdb",
            "dataset_config": None,
            "split": "test",
            "metrics": [
                {"name": "Accuracy", "type": "accuracy", "value": 0.93},
                {"name": "f1", "type": "f1", "value": 0.92},
            ],
        }
    ]
    assert repo["papers"] == ["https://arxiv.org/abs/1910.01108"]
    assert repo["architecture"] == {
        "model_type": "distilbert",
        "architectures": ["DistilBertForSequenceClassification"],
        "hidden_size": 768,
        "num_hidden_layers": 6,
        "vocab_size": 30522,
        "num_labels": 2,
    }
    assert repo["dependencies"] == {
        "library": "transformers",
        "packages": ["transformers"],
        "saved_with": {"transformers": "4.44.0"},
        "needs_custom_code": False,
    }
    assert repo["card_found"] is True


def test_template_card(make_info):
    spec = spec_of(make_info)
    repo = model_card.summarize(spec, TEMPLATE_CARD, None)

    assert "Developed by" in repo["description"]  # "Model Details" section
    assert repo["authors"] == ["Marine AI Lab, Example University"]
    assert repo["intended_use"] == (
        "Direct Use: Classify plankton images from imaging flow cytometers."
    )
    # placeholders are dropped, risks and out-of-scope use kept
    assert "More Information Needed" not in repo["limitations"]
    assert "North Atlantic" in repo["limitations"]
    assert repo["papers"] == [
        "https://arxiv.org/abs/2401.01234",
        "https://doi.org/10.5281/zenodo.123",
    ]
    assert repo["citation"].startswith("@article{plankton2024,")
    assert repo["evaluation"] == []
    assert repo["training_hyperparameters"] == {}


def test_no_card_no_config(make_info):
    repo = model_card.summarize(spec_of(make_info), None, None)
    assert repo["card_found"] is False
    assert repo["description"] is None
    assert repo["authors"] == [] and repo["evaluation"] == []
    assert repo["architecture"] == {}


def test_broken_yaml_header_is_ignored(make_info):
    card = "---\nlicense: [unclosed\n---\n\n## Model description\n\nWorks."
    repo = model_card.summarize(spec_of(make_info), card, None)
    assert repo["evaluation"] == []
    assert repo["description"] == "Works."


def test_long_sections_are_cut():
    sections = model_card.card_sections("## Description\n\n" + "word " * 1000)
    text = model_card.find_section(sections, "description")
    assert len(text) <= model_card.MAX_TEXT + 2
    assert text.endswith("…")


def test_timm_config():
    timm_config = {
        "architecture": "resnet50",
        "num_classes": 1000,
        "pretrained_cfg": {"input_size": [3, 224, 224], "crop_pct": 0.95},
    }
    assert model_card.architecture(timm_config) == {
        "architecture": "resnet50",
        "num_classes": 1000,
        "input_size": [3, 224, 224],
        "crop_pct": 0.95,
    }


def test_dependencies_of_tasks_and_models(make_info):
    video = spec_of(make_info, pipeline_tag="video-classification")
    assert model_card.dependencies(video, {})["packages"] == [
        "transformers",
        "torchcodec",
        "av",
        "ffmpeg (system)",
    ]
    voice = spec_of(
        make_info,
        pipeline_tag="text-to-speech",
        config={"model_type": "vits"},
    )
    packages = model_card.dependencies(voice, {})["packages"]
    assert "espeak-ng (system)" in packages
    st = spec_of(make_info, library_name="sentence-transformers")
    assert model_card.dependencies(st, {})["packages"][:2] == [
        "sentence-transformers",
        "transformers",
    ]


def test_hardware_estimate(make_info):
    small = spec_of(make_info)  # 250 MB of weights
    estimate = model_card.hardware(small)
    assert "parameters" not in estimate  # it is in the model record
    assert estimate["weights_gb"] == 0.24
    assert estimate["estimated_memory_gb"] == 0.3
    assert estimate["gpu_recommended"] is False
    vlm = spec_of(make_info, pipeline_tag="image-text-to-text")
    assert model_card.hardware(vlm)["gpu_recommended"] is True


def test_files_are_read_at_the_pinned_commit(monkeypatch):
    calls = []

    def download(model_id, filename, revision, token):
        calls.append((model_id, filename, revision))
        if filename == "config.json":
            return json.dumps(BERT_CONFIG)
        return TRAINER_CARD

    monkeypatch.setattr(model_card, "_download", download)
    files = model_card.fetch_repo_files("a/b", "abc123")
    assert files["config"]["hidden_size"] == 768
    assert files["card"].startswith("---")
    assert calls == [
        ("a/b", "README.md", "abc123"),
        ("a/b", "config.json", "abc123"),
    ]
    model_card.fetch_repo_files("a/b", "abc123")
    assert len(calls) == 2  # cached


def test_download_errors_leave_the_fields_empty(monkeypatch):
    def download(*args):
        raise OSError("404")

    monkeypatch.setattr(model_card, "_download", download)
    assert model_card.fetch_repo_files("a/b", "abc") == {
        "card": None,
        "config": None,
    }


def test_owner_and_parameters_from_the_hub(make_info):
    spec = spec_of(
        make_info,
        author="distilbert",
        safetensors=types.SimpleNamespace(total=66_955_010),
    )
    assert spec.author == "distilbert"
    assert spec.parameters == 66_955_010


def test_fair4ml_record_with_the_card(make_info):
    spec = spec_of(
        make_info,
        author="someone",
        safetensors=types.SimpleNamespace(total=66_955_010),
    )
    repo = model_card.summarize(spec, TRAINER_CARD, BERT_CONFIG)
    record = metadata.fair4ml_record(spec, repo=repo)

    assert record["description"].startswith("A small sentiment")
    assert record["fair4ml:intendedUse"].startswith("Sentiment")
    assert "other domains" in record["fair4ml:modelRisksBiasLimitations"]
    assert record["fair4ml:modelCategory"] == [
        "DistilBertForSequenceClassification"
    ]
    assert record["fair4ml:sharedBy"] == {
        "name": "someone",
        "url": "https://huggingface.co/someone",
    }
    evaluation = record["fair4ml:hasEvaluation"][0]
    assert evaluation["@type"] == "fair4ml:MLModelEvaluation"
    assert evaluation["evaluationDataset"]["name"] == "imdb"
    assert evaluation["evaluationMetrics"][0] == {
        "@type": "PropertyValue",
        "name": "Accuracy",
        "value": 0.93,
    }
    assert record["runtimePlatform"] == "transformers"
    assert record["softwareRequirements"] == [
        "transformers (saved with 4.44.0)",
    ]
    assert record["memoryRequirements"] == "about 0.3 GB"
    assert record["processorRequirements"] == "CPU"
    extra = {p["name"]: p["value"] for p in record["additionalProperty"]}
    assert extra["trainingHyperparameters"]["learning_rate"] == "2e-05"
    assert extra["architectureHyperparameters"]["num_hidden_layers"] == 6
    assert extra["numberOfParameters"] == 66_955_010


def test_each_fact_once_in_the_record(make_info):
    spec = spec_of(make_info, tags=["transformers", "text-classification",
                                    "bert", "dataset:imdb", "license:mit"])
    repo = model_card.summarize(spec, TRAINER_CARD, BERT_CONFIG)
    record = metadata.fair4ml_record(spec, repo=repo)
    assert "storageRequirements" not in record  # contentSize has the size
    assert "isBasedOn" not in record  # the same as url
    assert None not in record.values()
    extra = {p["name"]: p["value"] for p in record["additionalProperty"]}
    # the class names are in modelCategory only
    assert "architectures" not in extra["architectureHyperparameters"]
    assert "model_type" not in extra["architectureHyperparameters"]
    # library and task have their own properties
    assert record["keywords"] == ["bert"]
    text = json.dumps(record)
    assert text.count("66955010") <= 1


def test_fair4ml_record_without_the_card(make_info):
    record = metadata.fair4ml_record(spec_of(make_info))
    assert "description" not in record
    extra = {p["name"]: p["value"] for p in record["additionalProperty"]}
    assert extra["trainingHyperparameters"] == {}


def test_describe_includes_the_card(make_info, hub_returns, monkeypatch):
    hub_returns(make_info())

    def download(model_id, filename, revision, token):
        if filename == "README.md":
            return TRAINER_CARD
        return json.dumps(BERT_CONFIG)

    monkeypatch.setattr(model_card, "_download", download)
    info = hfloader.describe()
    assert info["model_card"]["evaluation"][0]["dataset"] == "imdb"
    assert info["fair4ml"]["description"].startswith("A small sentiment")


def test_inline_model_description(make_info):
    card = (
        "# A model\n\n## Model Details\n\n"
        "**Model Description:** A **fine-tuned** sentiment model.\n\n"
        "- **Developed by:** Someone\n"
    )
    repo = model_card.summarize(spec_of(make_info), card, None)
    assert repo["description"] == "A fine-tuned sentiment model."
    assert repo["authors"] == ["Someone"]


def test_other_names_of_the_sizes():
    distilbert = {"dim": 768, "n_layers": 6, "n_heads": 12, "hidden_dim": 3072}
    assert model_card.architecture(distilbert) == distilbert
    gpt2 = {"n_embd": 768, "n_layer": 12, "n_head": 12}
    assert model_card.architecture(gpt2) == gpt2


def test_benchmark_subset_in_the_evaluation(make_info):
    card = (
        "---\nmodel-index:\n- name: m\n  results:\n  - task:\n"
        "      type: text-classification\n    dataset:\n      name: glue\n"
        "      type: glue\n      config: sst2\n      split: validation\n"
        "    metrics:\n    - type: accuracy\n      value: 0.91\n---\n"
    )
    spec = spec_of(make_info)
    repo = model_card.summarize(spec, card, None)
    assert repo["evaluation"][0]["dataset_config"] == "sst2"
    record = metadata.fair4ml_record(spec, repo=repo)
    dataset = record["fair4ml:hasEvaluation"][0]["evaluationDataset"]
    assert dataset["name"] == "glue / sst2"
