# ai4os-hf-loader

Deploy models from the [Hugging Face Hub](https://huggingface.co/models) on the
[AI4OS / AI4EOSC](https://dashboard.cloud.ai4eosc.eu) platform with one click,
without writing a module for each model.

This loader is an adaptation of the
[Hugging Face Inference Toolkit](https://github.com/huggingface/huggingface-inference-toolkit)
(the server behind Hugging Face Inference Endpoints) to the AI4OS platform.
It keeps the toolkit's idea: one container image serves any Hub model, chosen
with environment variables (model, version, task) and run through the
library's own pipeline. It adapts it to the platform: the DEEPaaS API and a
web UI with a form per task, the dashboard catalogue, FAIR4ML metadata, and
checks on every model before it is loaded. Unlike the toolkit, it never runs
code or installs packages from a custom model repository (`handler.py`,
`requirements.txt`, remote code).

## What a user does

1. In the dashboard's **Tools** catalogue, the user opens *Hugging Face model loader*
   and clicks deploy.
2. In the form, they either pick a model from the **Hugging Face model** dropdown,
   or type any other public model in **Custom Hugging Face model (advanced)**,
   as `owner/name` (`dslim/bert-base-NER`) or as the link to its page
   (`https://huggingface.co/dslim/bert-base-NER`). For a custom model they may
   also choose a **version** (a branch, a tag such as `v1.0`, a pull request
   `refs/pr/3` or a commit), or paste a link to one
   (`https://huggingface.co/dslim/bert-base-NER/tree/v1.0`). The version is
   checked and deployed; without one, the current version is used.
3. The platform checks a custom model before deploying it. If it is not
   suitable, the form says why (for example: *its task 'text-generation' is not
   supported; it has no safetensors weights*).
4. The deployment opens a **web UI** (port 80) with the right input for the
   model: an image, audio or video upload or a text box, plus the task's
   options.
   The same model is available through the **DEEPaaS API** (port 5000).

Every answer names the exact model version that produced it:

```json
{
  "model": "dslim/bert-base-NER",
  "revision": "<40-character commit SHA>",
  "task": "token-classification",
  "predictions": [
    {"entity_group": "PER", "score": 0.99, "word": "Ada Lovelace", "start": 0, "end": 12},
    {"entity_group": "ORG", "score": 0.99, "word": "Karlsruhe Institute of Technology", "start": 26, "end": 59}
  ]
}
```

## How it works

```
 Use cases (WP9) nominate models
            │
            ▼
 Hugging Face collection ──weekly──► hfloader.filter_models ──► models/filtered_models.json
 (FLUID-AI organisation)              checks every model,          (id, commit SHA, task,
                                      pins its commit               licence, size; plus
                                                                    models/rejected.json)
                                                │
                                                ▼  read by the platform API (ai4-papi)
 Dashboard form: dropdown (catalogue) or custom model id ──► custom ids checked now
                                                │
                                                ▼  Nomad job with MODEL_NAME,
                                                   MODEL_REVISION (commit), HF_TASK
 Container: checks the model again ─► downloads safetensors at that commit ─► backend
            └─► DEEPaaS API :5000  +  Gradio web UI :80
```

The model is checked three times with the same rules: when the catalogue is
built, when a user types a custom model, and when the container starts. The
commit that was checked is the one that is loaded, so a deployment never
changes behind the user's back when the model's owner uploads a new version.

## Which models can be served

A model is served only if **all** of these hold (`hfloader/hub.py`):

| Rule | Why |
|---|---|
| Its library is `transformers`, `timm` or `sentence-transformers` | Each library needs a backend that loads it with no extra code (`hfloader/backends.py`) |
| Its task is one of those below, for its library | Each task needs an input form and an adapter (`hfloader/tasks.py`) |
| The image's libraries know its architecture (`model_type` for transformers and sentence-transformers, the architecture for timm) | A model newer than the image's transformers would fail on the first request (`hfloader/compat.py`). The weekly workflow publishes the known types in `models/supported_model_types.json`, which the platform API uses for custom models; `requirements.txt` pins transformers so the list matches the image |
| It is public and not disabled | Gated models need a token (`HF_TOKEN`), not supported on the platform yet |
| It needs no code from its repository | `trust_remote_code` is never enabled: that code would run unreviewed |
| It has `safetensors` weights | Pickle weights (`.bin`, `.pt`) can run code when loaded; only safetensors are loaded |
| Its licence is on the allow-list | Permissive licences only (Apache-2.0, MIT, BSD, CC-BY-4.0, ...) |
| Its weights are at most 5 GB | Fits the platform's CPU/GPU nodes |
| The Hub's security scans found nothing unsafe in its files | Malware and pickle scans (`unsafe` or `caution` on a loadable file). Training leftovers the loader never downloads or opens (`training_args.bin`, optimizer and `rng_state` files, `checkpoint-*/` folders) are not counted |

| Task | Libraries | Input | Options | Example model |
|---|---|---|---|---|
| image-classification | transformers, timm | image | `top_k` | `google/vit-base-patch16-224`, `timm/resnet50.a1_in1k` |
| object-detection | transformers | image | `threshold` | `facebook/detr-resnet-50` |
| image-segmentation | transformers | image | `threshold` (masks as base64 PNG) | `facebook/detr-resnet-50-panoptic` |
| zero-shot-image-classification | transformers | image | `candidate_labels`, `hypothesis_template` | `google/siglip-base-patch16-224` |
| zero-shot-object-detection | transformers | image | `candidate_labels`, `threshold`, `top_k` | `google/owlvit-base-patch32` |
| depth-estimation | transformers | image | – (depth map as base64 PNG + statistics) | `depth-anything/Depth-Anything-V2-Small-hf` |
| image-feature-extraction | transformers, timm | image | `pooling` (timm: the model's own pooling, or `none`) | `facebook/dinov2-small`, `timm/vit_small_patch14_dinov2.lvd142m` |
| text-classification | transformers | text | `top_k` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` |
| token-classification | transformers | text | `aggregation_strategy` | `dslim/bert-base-NER` |
| fill-mask | transformers | text | `top_k` | `google-bert/bert-base-uncased` |
| zero-shot-classification | transformers | text | `candidate_labels`, `multi_label` | `facebook/bart-large-mnli` |
| feature-extraction | transformers, sentence-transformers | text | `pooling` | `sentence-transformers/all-MiniLM-L6-v2` |
| sentence-similarity | sentence-transformers | text | `sentences` (one per line) | `sentence-transformers/all-MiniLM-L6-v2` |
| automatic-speech-recognition | transformers | audio | `return_timestamps`, `chunk_length_s` | `openai/whisper-tiny` |
| audio-classification | transformers | audio | `top_k` | `superb/wav2vec2-base-superb-ks` |
| zero-shot-audio-classification | transformers | audio | `candidate_labels`, `hypothesis_template` | `laion/clap-htsat-fused` (tagged audio-classification on the Hub: set `HF_TASK`) |
| table-question-answering | transformers | text (the question) | `table` (CSV) | `google/tapas-large-finetuned-wtq` (TAPAS only: transformers 5 removed TAPEX) |
| document-question-answering | transformers | image | `question`, `top_k` (OCR with Tesseract for LayoutLM-like models) | `impira/layoutlm-document-qa` |
| image-text-to-text | transformers | image | `prompt`, `max_new_tokens` | `HuggingFaceTB/SmolVLM-256M-Instruct` |
| mask-generation | transformers | image | `points_per_batch`, `pred_iou_thresh`, `top_k` (masks as base64 PNG) | `facebook/sam-vit-base` |
| text-to-audio | transformers | text | – (audio as base64 WAV, playable in the web UI) | `kakao-enterprise/vits-ljs` (tagged text-to-speech; VITS models use espeak-ng) |
| video-classification | transformers | video | `top_k` | `facebook/vjepa2-vitl-fpc16-256-ssv2` |

The example models passed the rules when this was written (they are the
models of `scripts/try_tasks.py`). For a `sentence-transformers` model the embedding uses the
model's own pooling. Not offered:

* text generation (chat models): the platform serves them with vLLM in its
  separate LLM tool;
* any-to-any (general multimodal generation) and keypoint matching (it needs
  two images per request);
* summarization, translation and image captioning: transformers 5 removed
  those pipelines (image-text-to-text covers captioning);
* image generation (`diffusers`): planned, see below.

## The catalogue (`models/filtered_models.json`)

The dropdown shows the models in `models/filtered_models.json`, which the
platform API reads from this repository's `main` branch. The workflow
`.github/workflows/filter_models.yml` rebuilds it every week.

```bash
# curated (the T15.2 plan): only the models of FLUID-AI's collection(s)
python -m hfloader.filter_models --collection <owner>/<collection-slug> \
    --rejected models/rejected.json

# fallback: the 100 most downloaded eligible models of every task
python -m hfloader.filter_models --per-task 100 --rejected models/rejected.json
```

In curated mode, the note of each collection item (for example, which use case
asked for the model) is kept in the catalogue, a model whose commit has not
changed since the last run is not checked again, and models removed from the
collection drop out. `models/rejected.json` lists every model that was left
out, with the reasons, so the use cases can see why.

| Option | Default | Meaning |
|---|---|---|
| `--collection SLUG` | none | Check only this collection's models (can be repeated) |
| `--tasks` | all | Tasks to include (default mode) |
| `--per-task` | `100` | Eligible models to keep per task; `0` keeps all |
| `--max-candidates` | `1500` | Most models to examine per task; `0` means no limit |
| `--output` | `models/filtered_models.json` | Catalogue file |
| `--rejected` | none | File for the rejected models and the reasons |

Set `HF_TOKEN` (a read-only token) for higher Hub rate limits; the script also
waits and retries when the Hub answers "too many requests".


## Run it yourself

Locally, with Python 3.10 or later:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e . -r requirements-test.txt
export MODEL_NAME=google/vit-base-patch16-224
deepaas-run --listen-ip 0.0.0.0 --listen-port 5000
```

Open http://localhost:5000/ui: *metadata* shows the model, its commit, licence,
task options and a FAIR4ML record; *predict* runs it. For the web UI:

```bash
pip install -r requirements-ui.txt
HFLOADER_UI_PORT=8080 python -m hfloader.ui        # once deepaas-run is up
```

With Docker (the image installs the code from GitHub, from the branch given by
`--build-arg branch=...`, `main` by default; push your changes before building):

```bash
docker build --platform linux/amd64 --build-arg branch=main -t ai4os-hf-loader:local .
docker run --rm -p 5000:5000 -p 8080:80 -e MODEL_NAME=dslim/bert-base-NER \
    -v ~/hf_cache:/srv/hf-cache ai4os-hf-loader:local
```

To run a model exactly as the platform would, also set `MODEL_REVISION` (the
commit SHA) and `HF_TASK`.

## Configuration

All settings are environment variables (`hfloader/config.py`).

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Model to serve (`owner/name`) |
| `MODEL_REVISION` | latest | Branch, tag or commit; the platform passes the checked commit |
| `HF_TASK` | the model's `pipeline_tag` | Force a task |
| `HF_TOKEN` | none | Access token, for gated models and higher rate limits |
| `HF_HOME` | `/srv/hf-cache` (Docker) | Download folder; on shared storage, each model downloads once |
| `HFLOADER_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:1`, ... |
| `HFLOADER_ALLOWED_LIBRARIES` | `transformers,timm,sentence-transformers` | Comma-separated Hub library names |
| `HFLOADER_ALLOWED_LICENSES` | permissive licences | Comma-separated Hub licence ids, `*` for any |
| `HFLOADER_MAX_MODEL_SIZE_GB` | `5` | Largest weights accepted |
| `HFLOADER_ENFORCE_ELIGIBILITY` | `true` | Refuse models that break the rules |
| `HFLOADER_UI` | `true` | Start the web UI on port 80 (if gradio is installed) |
| `HFLOADER_UI_PORT` | `80` | Port of the web UI |
| `HFLOADER_API_URL` | `http://127.0.0.1:5000/v2/models/hfloader` | API the web UI calls |

## Model metadata and the FAIR4ML record

The metadata of a deployment (DEEPaaS "metadata", also shown by the web UI)
describes the model from three sources, all read at the pinned commit:

| Source | What it gives |
|---|---|
| The Hub's API (`hfloader/hub.py`) | id, commit, task, library, licence, owner, size, number of parameters, downloads, tags (datasets, base model, papers), security scans, eligibility |
| The model card, `README.md` (`hfloader/model_card.py`) | description, intended use, risks and limitations, authors ("Developed by"), papers (arXiv, DOI) and BibTeX citation, evaluation results (`model-index`), training hyperparameters (the Trainer's "Training hyperparameters" list) |
| `config.json` (`hfloader/model_card.py`) | architecture and its hyperparameters (layers, hidden size, labels, input size; timm's `pretrained_cfg`), the library version it was saved with |

From these the loader also derives the software the model needs (library,
packages and system programs of its task) and a rough hardware estimate
(memory about 1.2 x the weights; GPU recommended above 2 GB or for
image-text-to-text, mask-generation and video). Model cards follow no strict
format, so the card fields are best effort and may be empty. The loader never
opens `training_args.bin` (a pickle file).

`model_card` holds these fields as read; `fair4ml` maps everything to a FAIR4ML
0.1.0 / schema.org JSON-LD record for the FLUID-AI model registry (T11.3):
`description`, `author`, `citation`, `fair4ml:intendedUse`,
`fair4ml:modelRisksBiasLimitations`, `fair4ml:modelCategory`,
`fair4ml:sharedBy`, `fair4ml:hasEvaluation` (`fair4ml:MLModelEvaluation` with
`evaluationMetrics`), `softwareRequirements`, `memoryRequirements`,
`processorRequirements`. FAIR4ML has no hyperparameter
property, so the architecture and training hyperparameters and the number of
parameters are in `additionalProperty` for now. The mapping is a draft to agree
with T11.1 (MLDCAT-AP, FAIR4ML).

To get the FAIR4ML record of any model as a JSON file, without downloading
its weights: `python scripts/model_metadata.py <owner/name> [--revision v1.0]
[--out file.json]`; `--full` writes everything a deployment returns instead.

## Development

```
hfloader/            the loader
  config.py          settings from environment variables
  hub.py             model metadata and eligibility rules
  tasks.py           one adapter per task (to add a task: one function + one TaskSpec)
  model_card.py      reads the model card and config.json (metadata)
  backends.py        one backend per Hub library (load + run)
  filter_models.py   builds models/filtered_models.json
  metadata.py        FAIR4ML record
  ui.py              Gradio web UI, a client of the API
  __init__.py        warm(), predict(), describe()
api/                 DEEPaaS interface (installed as hfloader.api)
tests/               offline tests: no network, torch, timm, transformers or gradio
.sqa/                CI test configuration (Jenkins)
```

```bash
pytest tests          # or: tox
```

`scripts/try_tasks.py`  test at least one model per input type
(image, text, audio, video) and per library (transformers, timm,
sentence-transformers) locally: it downloads one small model per
task (chosen to pass the rules) and runs a prediction through the same code
a deployment uses. `python scripts/try_tasks.py --list` shows the cases;
`python scripts/try_tasks.py depth-estimation timm` runs some of them. Add
`--save results/` to keep each answer and its files (the WAV of text-to-audio,
the depth map, the masks) to listen to or look at.

## Third-party software

The loader's own code is under the MIT licence (see `LICENSE`). The
Docker image also contains separate programs and libraries under their own
licences, among them FFmpeg (built with GPL components in Ubuntu), espeak-ng
and phonemizer (GPL-3.0), Tesseract OCR (Apache-2.0), PyTorch (BSD-3-Clause)
and the Hugging Face libraries (Apache-2.0). They are used as they are, without
changes. Each model keeps the licence shown on its Hugging Face page; the loader
only serves models with a licence on its allow-list.
