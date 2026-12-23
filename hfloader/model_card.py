"""Read what a model's repository says about the model.

The Hub's API gives the facts the eligibility rules need (hub.ModelSpec).
The rest of what a registry wants to know is in two files of the
repository, read here at the pinned commit:

* README.md, the model card: a YAML header (licence, datasets, evaluation
  results as "model-index") and a Markdown text (description, intended
  use, limitations, authors, training hyperparameters, citation);
* config.json: the architecture and its hyperparameters, and the library
  version the model was saved with.

Model cards are written by people and follow no strict format, so every
field here is best effort: missing or unreadable parts are left empty,
and reading them never stops the loader.
"""

import functools
import json
import logging
import re

from hfloader import config

logger = logging.getLogger(__name__)

CARD_FILE = "README.md"
CONFIG_FILE = "config.json"

# Longest text kept from one section of a card
MAX_TEXT = 1500
# Placeholders of the Hub's model card template
_PLACEHOLDER = re.compile(r"\[?More Information Needed\]?", re.IGNORECASE)

# Hyperparameters of the architecture worth showing, from config.json
_ARCHITECTURE_KEYS = (
    "model_type",
    "architectures",
    "architecture",  # timm
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "intermediate_size",
    "hidden_act",
    # the same under other names (DistilBERT; GPT-2 and similar)
    "dim",
    "n_layers",
    "n_heads",
    "hidden_dim",
    "activation",
    "n_embd",
    "n_layer",
    "n_head",
    "d_model",
    "encoder_layers",
    "decoder_layers",
    "vocab_size",
    "max_position_embeddings",
    "image_size",
    "patch_size",
    "num_channels",
    "num_classes",  # timm
    "torch_dtype",
    "dtype",
)

# Packages (and system programs) that a task needs beyond its library
_TASK_EXTRAS = {
    "automatic-speech-recognition": ["ffmpeg (system)"],
    "audio-classification": ["ffmpeg (system)"],
    "zero-shot-audio-classification": ["ffmpeg (system)"],
    "table-question-answering": ["pandas"],
    "document-question-answering": ["pytesseract", "tesseract-ocr (system)"],
    "video-classification": ["torchcodec", "av", "ffmpeg (system)"],
}
# ... and that some model families need
_MODEL_TYPE_EXTRAS = {"vits": ["phonemizer", "espeak-ng (system)"]}

# Tasks that are slow without a GPU, whatever the model's size
_GPU_TASKS = {"image-text-to-text", "mask-generation", "video-classification"}
# Above this size (weights), a GPU is recommended
_GPU_FROM_BYTES = 2 * 1024**3


# --------------------------------------------------------------- download


def _download(model_id, filename, revision, token):
    """Download one file of the repository and return its text, or None."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        model_id, filename, revision=revision, token=token
    )
    with open(path, encoding="utf-8") as file:
        return file.read()


@functools.lru_cache(maxsize=32)
def fetch_repo_files(model_id, revision):
    """The model card and the config of a repository at a commit.

    Returns {"card": text or None, "config": dict or None}.
    """
    files = {"card": None, "config": None}
    for key, filename in (("card", CARD_FILE), ("config", CONFIG_FILE)):
        try:
            text = _download(model_id, filename, revision, config.HF_TOKEN)
        except Exception as err:  # pylint: disable=broad-except
            logger.info("No %s for %s: %s", filename, model_id, err)
            continue
        if text is None:
            continue
        if key == "config":
            try:
                files[key] = json.loads(text)
            except ValueError:
                logger.info("Unreadable %s for %s", filename, model_id)
        else:
            files[key] = text
    return files


# ------------------------------------------------------------- the card


def split_card(text):
    """Split a model card into its YAML header (a dict) and its Markdown."""
    text = text or ""
    match = re.match(r"^---\s*\n(.*?)\n---\s*(\n|$)", text, re.DOTALL)
    if not match:
        return {}, text
    try:
        import yaml

        header = yaml.safe_load(match.group(1)) or {}
    except Exception:  # pylint: disable=broad-except
        header = {}
    if not isinstance(header, dict):
        header = {}
    return header, text[match.end():]


def card_sections(body):
    """The sections of a Markdown text: a list of (level, title, text)."""
    sections = []
    level, title, lines = 0, "", []
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            sections.append((level, title, "\n".join(lines).strip()))
            level = len(heading.group(1))
            title = heading.group(2).strip().strip("#").strip()
            lines = []
        else:
            lines.append(line)
    sections.append((level, title, "\n".join(lines).strip()))
    return sections


def _clean(text):
    """Text of a section without images, HTML, placeholders or code."""
    text = re.sub(r"```.*?```", "", text or "", flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)  # images
    text = re.sub(r"<[^>]+>", "", text)  # HTML tags
    text = _PLACEHOLDER.sub("", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)  # bold
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT].rsplit(" ", 1)[0] + " …"
    return text or None


def _subsections(sections, index):
    """Indexes of the subsections of the section at `index`."""
    level = sections[index][0]
    inside = []
    for sub_index in range(index + 1, len(sections)):
        if sections[sub_index][0] <= level:
            break
        inside.append(sub_index)
    return inside


def _with_subsections(sections, index):
    """The text of a section followed by that of its subsections."""
    parts = [_clean(sections[index][2])]
    for sub_index in _subsections(sections, index):
        _, sub_title, sub_text = sections[sub_index]
        sub_text = _clean(sub_text)
        if sub_text:  # skip empty ones and template placeholders
            parts.append(f"{sub_title}: {sub_text}")
    return "\n\n".join(part for part in parts if part)


def find_section(sections, pattern, subsections=True):
    """Clean text of the sections whose title matches `pattern`."""
    regex = re.compile(pattern, re.IGNORECASE)
    found, covered = [], set()
    for index, (_, title, text) in enumerate(sections):
        if index in covered or not (title and regex.search(title)):
            continue
        if subsections:
            covered.update(_subsections(sections, index))
            text = _with_subsections(sections, index)
        text = _clean(text)
        if text and text not in found:
            found.append(text)
    return "\n\n".join(found) or None


def _first_paragraph(sections):
    """The first real paragraph of the card, as a fallback description."""
    for _, _, text in sections:
        for paragraph in re.split(r"\n\s*\n", text or ""):
            cleaned = _clean(paragraph)
            if cleaned and not cleaned.startswith(("|", "-", "*", ">")):
                if len(cleaned) > 40:
                    return cleaned
    return None


def _inline_description(body):
    """The "**Model Description:** ..." line of the Hub's card template."""
    match = re.search(
        r"\*\*Model\s+Description:?\*\*:?\s*(.+)", body or "", re.IGNORECASE
    )
    return _clean(match.group(1)) if match else None


def authors(body):
    """Who developed the model, as the card's template states it."""
    found = []
    pattern = r"\*\*(?:Developed|Created|Trained)\s+by:?\*\*:?\s*(.+)"
    for match in re.finditer(pattern, body or "", re.IGNORECASE):
        names = _clean(match.group(1))
        if names:
            found.append(names.strip(" .,"))
    return found


def papers(body, tags=()):
    """Links to the papers of the model (arXiv tags and links, DOIs)."""
    ids = [tag.split(":", 1)[1] for tag in tags if tag.startswith("arxiv:")]
    ids += re.findall(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", body or "")
    links = [f"https://arxiv.org/abs/{paper}" for paper in ids]
    links += [
        f"https://doi.org/{doi.rstrip('.,)')}"
        for doi in re.findall(r"doi\.org/(10\.\d{4,9}/\S+)", body or "")
    ]
    return list(dict.fromkeys(links))  # unique, in order


def bibtex(body):
    """The first BibTeX entry of the card, if any."""
    match = re.search(r"```\s*(?:bibtex|bib)?\s*\n(\s*@\w+\s*\{.*?)```",
                      body or "", re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def training_hyperparameters(sections):
    """The "Training hyperparameters" list of a card, as {name: value}.

    Cards written by the Hugging Face Trainer list them as "- name: value".
    """
    values = {}
    for _, title, text in sections:
        if re.search(r"training\s+hyper-?parameters", title or "", re.I):
            for line in (text or "").splitlines():
                match = re.match(r"^\s*[-*]\s*([^:]{1,60}):\s*(.+?)\s*$", line)
                if match:
                    name = match.group(1).strip().strip("*` ")
                    values[name] = match.group(2).strip().strip("`")
    return values


def evaluation_results(header):
    """The evaluation results of the card's "model-index" header.

    Returns a list of {"task", "dataset", "split", "metrics": [...]}.
    """
    results = []
    model_index = header.get("model-index") or []
    if not isinstance(model_index, list):
        return results
    for entry in model_index:
        for result in (entry or {}).get("results") or []:
            if not isinstance(result, dict):
                continue
            task = result.get("task") or {}
            dataset = result.get("dataset") or {}
            metrics = [
                {
                    "name": metric.get("name") or metric.get("type"),
                    "type": metric.get("type"),
                    "value": metric.get("value"),
                }
                for metric in result.get("metrics") or []
                if isinstance(metric, dict)
            ]
            if metrics:
                results.append(
                    {
                        "task": task.get("type") or task.get("name"),
                        "dataset": dataset.get("name") or dataset.get("type"),
                        "dataset_id": dataset.get("type"),
                        # the subset of a benchmark (e.g. sst2 of glue)
                        "dataset_config": dataset.get("config"),
                        "split": dataset.get("split"),
                        "metrics": metrics,
                    }
                )
    return results


# ------------------------------------------------------------ the config


def architecture(model_config):
    """The architecture's hyperparameters, from config.json."""
    model_config = model_config or {}
    values = {
        key: model_config[key]
        for key in _ARCHITECTURE_KEYS
        if model_config.get(key) is not None
    }
    labels = model_config.get("id2label")
    if isinstance(labels, dict):
        values["num_labels"] = len(labels)
    pretrained = model_config.get("pretrained_cfg") or {}  # timm
    for key in ("input_size", "mean", "std", "crop_pct", "interpolation"):
        if pretrained.get(key) is not None:
            values[key] = pretrained[key]
    return values


def dependencies(spec, model_config):
    """What the model needs to run, besides Python and PyTorch."""
    model_config = model_config or {}
    packages = [spec.library] if spec.library else []
    if spec.library == "sentence-transformers":
        packages.append("transformers")
    packages += _TASK_EXTRAS.get(spec.task, [])
    packages += _MODEL_TYPE_EXTRAS.get(spec.model_type, [])
    saved_with = {
        name: model_config[key]
        for name, key in (
            ("transformers", "transformers_version"),
            ("timm", "timm_version"),
        )
        if model_config.get(key)
    }
    return {
        "library": spec.library,
        "packages": list(dict.fromkeys(packages)),
        "saved_with": saved_with,
        "needs_custom_code": spec.custom_code,
    }


def hardware(spec):
    """A rough estimate of what the model needs to run.

    The memory is the size of the weights plus a fifth for the rest of
    inference; real use depends on the input size and batch. (The number
    of parameters is in the model record, spec.parameters.)
    """
    size = spec.size_bytes
    gigabytes = size / 1024**3 if size else None
    estimate = {
        "weights_gb": round(gigabytes, 2) if size else None,
        "estimated_memory_gb": round(gigabytes * 1.2, 1) if size else None,
    }
    big = bool(size and size >= _GPU_FROM_BYTES)
    estimate["gpu_recommended"] = big or spec.task in _GPU_TASKS
    return estimate


# -------------------------------------------------------------- together


def summarize(spec, card_text=None, model_config=None):
    """Everything the card and config say, as one dict for the metadata."""
    header, body = split_card(card_text)
    sections = card_sections(body)
    description = (
        _inline_description(body)
        or find_section(
            sections,
            r"^(model\s+)?(description|summary|overview|details)$",
        )
        or _first_paragraph(sections)
    )
    return {
        "description": description,
        "intended_use": find_section(
            sections, r"intended\s+use|^uses$|direct\s+use|use\s+cases"
        ),
        "limitations": find_section(
            sections, r"limitation|bias|risk|out-of-scope"
        ),
        "authors": authors(body),
        "papers": papers(body, spec.tags),
        "citation": bibtex(body),
        "evaluation": evaluation_results(header),
        "training_hyperparameters": training_hyperparameters(sections),
        "architecture": architecture(model_config),
        "dependencies": dependencies(spec, model_config),
        "hardware": hardware(spec),
        "card_found": card_text is not None,
    }


def describe_repo(spec):
    """Download the card and config of `spec` (cached) and summarize them."""
    files = fetch_repo_files(spec.model_id, spec.sha or config.MODEL_REVISION)
    return summarize(spec, files["card"], files["config"])
